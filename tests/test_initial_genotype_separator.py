import sys

import pytest

from bio2zarr import vcf, vcf_utils, vcz_verification

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="VCF support requires cyvcf2"
)


def test_initial_genotype_separator(tmp_path):
    path = tmp_path / "initial_genotype_separator.vcf"
    path.write_text(
        "##fileformat=VCFv4.4\n"
        "##contig=<ID=synthetic,length=20>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample_1\tsample_2\n"
        "synthetic\t5\t.\tA\tT\t.\tPASS\t.\tGT\t/0/1\t|1|0\n"
        "synthetic\t6\t.\tA\tT\t.\tPASS\t.\tGT\t/1\t/0/0\n",
        encoding="utf-8",
    )
    with vcf_utils.VcfFile(path) as records:
        try:
            next(records.vcf)
        except Exception as exc:
            if "htslib::bcf_read" not in str(exc):
                raise
            pytest.skip("The installed HTSlib does not parse the VCF 4.4 syntax")

    zarr_path = tmp_path / "out.zarr"
    root = vcf.convert([path], zarr_path, worker_processes=0)
    assert root["call_genotype"][:].tolist() == [[[0, 1], [1, 0]], [[1, -2], [0, 0]]]
    assert root["call_genotype_phased"][:].tolist() == [[False, True], [False, False]]
    vcz_verification.verify(path, zarr_path)
