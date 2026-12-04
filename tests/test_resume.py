"""Integration tests of the checkpoint store and the existing VCF format."""
from __future__ import annotations

from dataclasses import replace
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pytest

from polydose.checkpoint import CallCheckpointStore
from polydose.panel import load_sites
from polydose.sv import SvSite
from polydose.vcf_out import StreamingVcfWriter


@pytest.fixture
def cohort(tmp_path):
    # The first occurrence in the site file sets chromosome order.
    site_file = tmp_path / "sites.tsv"
    site_file.write_text("chr2\t10\tA\tG\nchr2\t30\tC\tT\nchr1\t12\tA\tC\nchr1\t60\tC\tG\n")
    sites = load_sites(site_file)
    sv = [
        SvSite("chr2", 20, 28, "DEL", -8, "del-1", "A", "A" * 30, "C" * 30, "G" * 30),
        SvSite("chr1", 60, 60, "INS", 75, "ins-1", "C", "C" * 30, "A" * 30, "T" * 30),
    ]
    return {
        "parameters": {"ploidy": 4, "backend": "rust", "theta": 0.05},
        "sample_names": ["sampleB", "sampleA"],
        "sites": sites,
        "chunks": [(0, 1), (1, 2), (2, 4)],
        "sv_sites_by_chunk": {0: [sv[0]], 2: [sv[1]]},
    }


def _write_vcf(path: Path, cohort, indices) -> tuple[str, list[str]]:
    ploidy = cohort["parameters"]["ploidy"]
    samples = cohort["sample_names"]
    with StreamingVcfWriter(path, cohort["sites"], samples, ploidy=ploidy, include_sv=True) as writer:
        for i in indices:
            start, stop = cohort["chunks"][i]
            ref = np.full((stop - start, len(samples)), 2, dtype=np.uint32)
            alt = np.full_like(ref, 1)
            post = np.zeros((len(ref), ploidy + 1, len(samples)), dtype=np.float32)
            post[:, (i + 1) % (ploidy + 1), :] = 1
            if i == 1:
                writer.write_chunk(start, stop, post, ref, alt)
            else:
                variant = cohort["sv_sites_by_chunk"][i][0]
                writer.write_mixed_chunk(start, stop, post, ref, alt, [variant], post[:1], ref[:1], alt[:1])
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    return "".join(line for line in lines if line.startswith("#")), [line for line in lines if not line.startswith("#")]


@pytest.mark.parametrize("basename", ["result.vcf", "result.vcf.gz"])
def test_interruption_skips_committed_chunks_and_matches_continuous_vcf(tmp_path, cohort, basename):
    continuous = tmp_path / "continuous.vcf"
    header, records = _write_vcf(continuous, cohort, range(3))
    assert any("\t<DEL>\t" in record for record in records)
    assert any("\t<INS>\t" in record for record in records)
    assert records[-2].split("\t")[1] == records[-1].split("\t")[1] == "60"

    output = tmp_path / basename
    computed = []

    def call(*, interrupt_at=None, cleanup=False):
        with CallCheckpointStore(tmp_path, **cohort) as store:
            for index in range(3):
                if store.has_chunk(index):
                    continue
                computed.append(index)
                _, body = _write_vcf(tmp_path / f"rendered-{index}.vcf", cohort, [index])
                with store.chunk_writer(index) as stream:
                    stream.write(body[0])
                    if index == interrupt_at:
                        raise InterruptedError("simulated interruption")
                    stream.writelines(body[1:])
            store.assemble(output, header, cleanup=cleanup)

    with pytest.raises(InterruptedError):
        call(interrupt_at=1)
    assert not output.exists()
    assert computed == [0, 1]
    committed = list((tmp_path / "call_ckpt").glob("*.vcfbody"))
    assert len(committed) == 1
    assert committed[0].name.split(".")[1] == hashlib.sha256(committed[0].read_bytes()).hexdigest()

    call()
    assert computed == [0, 1, 1, 2]
    reader = gzip.open if output.suffix == ".gz" else open
    with reader(output, "rt", encoding="utf-8") as observed:
        assert observed.read() == continuous.read_text(encoding="utf-8")
    call(cleanup=True)
    assert computed == [0, 1, 1, 2]
    assert not list((tmp_path / "call_ckpt").glob("*.vcfbody"))
    assert (tmp_path / "call_ckpt" / "manifest.json").is_file()


def test_corrupt_and_temporary_chunks_are_recomputed(tmp_path, cohort):
    continuous = tmp_path / "continuous.vcf"
    header, _ = _write_vcf(continuous, cohort, range(3))
    out = tmp_path / "existing.vcf"
    out.write_text("previous publication\n", encoding="utf-8")
    _, body = _write_vcf(tmp_path / "rendered.vcf", cohort, [0])
    with CallCheckpointStore(tmp_path, **cohort) as store:
        with store.chunk_writer(0) as stream:
            stream.writelines(body)
        original = next(store.path.glob("chunk-00000000.*.vcfbody"))
        original_bytes = original.read_bytes()
        corrupt = original_bytes.replace(b"PASS", b"FAIL", 1)
        assert corrupt != original_bytes
        original.write_bytes(corrupt)
        (store.path / "chunk-00000001.interrupted.tmp").write_bytes(b"truncated record")

    with CallCheckpointStore(tmp_path, **cohort) as store:
        assert not store.has_chunk(0)
        assert not store.has_chunk(1)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            store.assemble(out, header, cleanup=True)
        assert out.read_text(encoding="utf-8") == "previous publication\n"
        assert original.is_file()
        with store.chunk_writer(0) as stream:
            stream.writelines(body)
        assert store.has_chunk(0)
        with pytest.raises(ValueError, match="Missing checkpoint chunk 1"):
            store.assemble(out, header)
        assert out.read_text(encoding="utf-8") == "previous publication\n"
        for index in [1, 2]:
            _, recomputed = _write_vcf(tmp_path / f"rendered-{index}.vcf", cohort, [index])
            with store.chunk_writer(index) as stream:
                stream.writelines(recomputed)
        store.assemble(out, header)
        assert out.read_bytes() == continuous.read_bytes()


def test_manifest_checks_options_ordered_samples_sites_chunks_and_input_contents(tmp_path, cohort):
    input_file = tmp_path / "panel.bin"
    input_file.write_bytes(b"original panel")
    cohort["input_paths"] = {"panel": input_file}
    with CallCheckpointStore(tmp_path, **cohort):
        pass

    # Dictionaries with the same values in a different insertion order agree.
    same = {**cohort, "parameters": dict(reversed(tuple(cohort["parameters"].items())))}
    with CallCheckpointStore(tmp_path, **same):
        pass

    changed_sites = tmp_path / "changed.tsv"
    changed_sites.write_text("chr2\t10\tA\tC\nchr2\t30\tC\tT\nchr1\t12\tA\tC\nchr1\t60\tC\tG\n")
    options = [
        {"parameters": {**cohort["parameters"], "theta": 0.04}},
        {"sample_names": cohort["sample_names"][::-1]},
        {"sites": load_sites(changed_sites)},
        {"chunks": [(0, 2), (2, 3), (3, 4)]},
        {"sv_sites_by_chunk": {**cohort["sv_sites_by_chunk"], 0: [
            replace(cohort["sv_sites_by_chunk"][0][0], alt_junction="T" * 30),
        ]}},
    ]
    for change in options:
        with pytest.raises(ValueError, match="fingerprint"):
            with CallCheckpointStore(tmp_path, **(cohort | change)):
                pytest.fail(f"accepted changed {next(iter(change))}")

    input_file.write_bytes(b"changed! panel")
    with pytest.raises(ValueError, match="fingerprint"):
        with CallCheckpointStore(tmp_path, **cohort):
            pytest.fail("accepted changed input contents")


def test_exclusive_session_and_partial_or_unordered_body_rejected(tmp_path, cohort):
    _, body = _write_vcf(tmp_path / "rendered.vcf", cohort, [0])
    with CallCheckpointStore(tmp_path, **cohort) as store:
        with pytest.raises(RuntimeError, match="already in use"):
            with CallCheckpointStore(tmp_path, **cohort):
                pytest.fail("two checkpoint coordinators acquired the same lock")
        with pytest.raises(ValueError, match="Missing SNP"):
            with store.chunk_writer(0) as stream:
                stream.write(body[1])
        with pytest.raises(ValueError, match="out of order"):
            with store.chunk_writer(0) as stream:
                stream.writelines(reversed(body))
        assert not store.has_chunk(0)
        with store.chunk_writer(0) as stream:
            stream.writelines(body)
        assert store.has_chunk(0)


def test_missing_sv_prevents_chunk_commit(tmp_path, cohort):
    _, body = _write_vcf(tmp_path / "rendered.vcf", cohort, [0])
    with CallCheckpointStore(tmp_path, **cohort) as store:
        with pytest.raises(ValueError, match="Missing SV records"):
            with store.chunk_writer(0) as stream:
                stream.writelines(row for row in body if "\t<DEL>\t" not in row)
        assert not store.has_chunk(0)
        with store.chunk_writer(0) as stream:
            stream.writelines(body)
        assert store.has_chunk(0)
