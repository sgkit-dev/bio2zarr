import dataclasses
import json
import shutil
import sys
from unittest import mock

import click.testing as ct
import numcodecs
import numpy as np
import pytest
import tskit
import zarr

from bio2zarr import __main__ as main
from bio2zarr import cli, core, provenance

IS_WINDOWS = sys.platform == "win32"

DEFAULT_EXPLODE_ARGS = dict(
    column_chunk_size=64,
    compressor=None,
    worker_processes=core.DEFAULT_WORKER_PROCESSES,
    show_progress=True,
)

DEFAULT_DEXPLODE_PARTITION_ARGS = dict()

DEFAULT_DEXPLODE_INIT_ARGS = dict(
    worker_processes=core.DEFAULT_WORKER_PROCESSES,
    column_chunk_size=64,
    compressor=None,
    show_progress=True,
)

DEFAULT_ENCODE_ARGS = dict(
    schema_path=None,
    variants_chunk_size=None,
    samples_chunk_size=None,
    max_variant_chunks=None,
    worker_processes=core.DEFAULT_WORKER_PROCESSES,
    max_memory=None,
    show_progress=True,
    zarr_format=None,
)

DEFAULT_DENCODE_INIT_ARGS = dict(
    schema_path=None,
    variants_chunk_size=None,
    samples_chunk_size=None,
    max_variant_chunks=None,
    show_progress=True,
    zarr_format=None,
)

DEFAULT_DENCODE_PARTITION_ARGS = dict()

DEFAULT_DENCODE_FINALISE_ARGS = dict(show_progress=True)

DEFAULT_CREATE_INDEX_ARGS = dict()

DEFAULT_MKSHCHEMA_ARGS = dict(
    variants_chunk_size=None,
    samples_chunk_size=None,
    local_alleles=False,
)

DEFAULT_CONVERT_ARGS = dict(
    variants_chunk_size=None,
    samples_chunk_size=None,
    show_progress=True,
    worker_processes=core.DEFAULT_WORKER_PROCESSES,
    local_alleles=False,
    ploidy=None,
    zarr_format=None,
)

DEFAULT_TSKIT_CONVERT_ARGS = dict(
    model_mapping=mock.ANY,
    variants_chunk_size=None,
    samples_chunk_size=None,
    show_progress=True,
    worker_processes=core.DEFAULT_WORKER_PROCESSES,
    max_memory=None,
    zarr_format=None,
)

DEFAULT_PLINK_CONVERT_ARGS = dict(
    variants_chunk_size=None,
    samples_chunk_size=None,
    show_progress=True,
    worker_processes=core.DEFAULT_WORKER_PROCESSES,
    max_memory=None,
    zarr_format=None,
)


@dataclasses.dataclass
class FakeWorkSummary:
    num_partitions: int

    def asdict(self):
        return dataclasses.asdict(self)

    def asjson(self):
        return json.dumps(self.asdict())


def assert_vcf_model_mapping_equal(actual, expected):
    np.testing.assert_array_equal(actual.individuals_nodes, expected.individuals_nodes)
    np.testing.assert_array_equal(actual.individuals_name, expected.individuals_name)
    np.testing.assert_array_equal(
        actual.transformed_positions, expected.transformed_positions
    )
    assert actual.contig_length == expected.contig_length
    assert actual.contig_id == expected.contig_id
    assert actual.isolated_as_missing == expected.isolated_as_missing


class TestWithMocks:
    vcf_path = "tests/data/vcf/sample.vcf.gz"

    @pytest.mark.parametrize(("progress", "flag"), [(True, "-P"), (False, "-Q")])
    @mock.patch("bio2zarr.vcf.explode")
    def test_vcf_explode(self, mocked, tmp_path, progress, flag):
        icf_path = tmp_path / "icf"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["explode", self.vcf_path, str(icf_path), flag],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        args = dict(DEFAULT_EXPLODE_ARGS)
        args["show_progress"] = progress
        mocked.assert_called_once_with(str(icf_path), (self.vcf_path,), **args)

    @pytest.mark.parametrize("compressor", ["lz4", "zstd"])
    @mock.patch("bio2zarr.vcf.explode")
    def test_vcf_explode_compressor(self, mocked, tmp_path, compressor):
        icf_path = tmp_path / "icf"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["explode", self.vcf_path, str(icf_path), "-C", compressor],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        kwargs = dict(DEFAULT_EXPLODE_ARGS)
        kwargs["compressor"] = numcodecs.Blosc(
            compressor, clevel=7, shuffle=numcodecs.Blosc.NOSHUFFLE
        )
        mocked.assert_called_once_with(
            str(icf_path),
            (self.vcf_path,),
            **kwargs,
        )

    @pytest.mark.parametrize("compressor", ["lz4", "zstd"])
    @mock.patch("bio2zarr.vcf.explode_init")
    def test_vcf_dexplode_init_compressor(self, mocked, tmp_path, compressor):
        icf_path = tmp_path / "icf"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            [
                "dexplode-init",
                self.vcf_path,
                str(icf_path),
                "-n",
                "1",
                "-C",
                compressor,
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) > 0
        assert len(result.stderr) == 0
        kwargs = dict(DEFAULT_EXPLODE_ARGS)
        kwargs["compressor"] = numcodecs.Blosc(
            compressor, clevel=7, shuffle=numcodecs.Blosc.NOSHUFFLE
        )
        mocked.assert_called_once_with(
            str(icf_path),
            (self.vcf_path,),
            target_num_partitions=1,
            **kwargs,
        )

    @pytest.mark.parametrize("compressor", ["LZ4", "asdf"])
    @mock.patch("bio2zarr.vcf.explode")
    def test_vcf_explode_bad_compressor(self, mocked, tmp_path, compressor):
        runner = ct.CliRunner()
        icf_path = tmp_path / "icf"
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["explode", self.vcf_path, str(icf_path), "--compressor", compressor],
            catch_exceptions=False,
        )
        assert result.exit_code == 2
        assert "Invalid value for '-C'" in result.stderr
        mocked.assert_not_called()

    @mock.patch("bio2zarr.vcf.explode")
    def test_vcf_explode_multiple_vcfs(self, mocked, tmp_path):
        icf_path = tmp_path / "icf"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["explode", self.vcf_path, self.vcf_path, str(icf_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            str(icf_path), (self.vcf_path, self.vcf_path), **DEFAULT_EXPLODE_ARGS
        )

    @pytest.mark.parametrize("response", ["y", "Y", "yes"])
    @mock.patch("bio2zarr.vcf.explode")
    def test_vcf_explode_overwrite_icf_confirm_yes(self, mocked, tmp_path, response):
        icf_path = tmp_path / "icf"
        icf_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["explode", self.vcf_path, str(icf_path)],
            catch_exceptions=False,
            input=response,
        )
        assert result.exit_code == 0
        assert f"Do you want to overwrite {icf_path}" in result.stdout
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            str(icf_path), (self.vcf_path,), **DEFAULT_EXPLODE_ARGS
        )

    @pytest.mark.parametrize("response", ["y", "Y", "yes"])
    @mock.patch("bio2zarr.vcf.encode")
    def test_vcf_encode_overwrite_zarr_confirm_yes(self, mocked, tmp_path, response):
        icf_path = tmp_path / "icf"
        icf_path.mkdir()
        zarr_path = tmp_path / "zarr"
        zarr_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["encode", str(icf_path), str(zarr_path)],
            catch_exceptions=False,
            input=response,
        )
        assert result.exit_code == 0
        assert f"Do you want to overwrite {zarr_path}" in result.stdout
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            str(icf_path), str(zarr_path), **DEFAULT_ENCODE_ARGS
        )

    @pytest.mark.parametrize("force_arg", ["-f", "--force"])
    @mock.patch("bio2zarr.vcf.explode")
    def test_vcf_explode_overwrite_icf_force(self, mocked, tmp_path, force_arg):
        icf_path = tmp_path / "icf"
        icf_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["explode", self.vcf_path, str(icf_path), force_arg],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            str(icf_path), (self.vcf_path,), **DEFAULT_EXPLODE_ARGS
        )

    @pytest.mark.parametrize("force_arg", ["-f", "--force"])
    @mock.patch("bio2zarr.vcf.encode")
    def test_vcf_encode_overwrite_icf_force(self, mocked, tmp_path, force_arg):
        icf_path = tmp_path / "icf"
        icf_path.mkdir()
        zarr_path = tmp_path / "zarr"
        zarr_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["encode", str(icf_path), str(zarr_path), force_arg],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            str(icf_path),
            str(zarr_path),
            **DEFAULT_ENCODE_ARGS,
        )

    @mock.patch("bio2zarr.vcf.explode")
    def test_vcf_explode_missing_vcf(self, mocked, tmp_path):
        icf_path = tmp_path / "icf"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["explode", "no_such_file", str(icf_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 2
        assert len(result.stdout) == 0
        assert "'no_such_file' does not exist" in result.stderr
        mocked.assert_not_called()

    @pytest.mark.parametrize("response", ["n", "N", "No"])
    @mock.patch("bio2zarr.vcf.explode")
    def test_vcf_explode_overwrite_icf_confirm_no(self, mocked, tmp_path, response):
        icf_path = tmp_path / "icf"
        icf_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["explode", self.vcf_path, str(icf_path)],
            catch_exceptions=False,
            input=response,
        )
        assert result.exit_code == 1
        assert "Aborted" in result.stderr
        mocked.assert_not_called()

    @mock.patch("bio2zarr.vcf.explode")
    def test_vcf_explode_missing_and_existing_vcf(self, mocked, tmp_path):
        icf_path = tmp_path / "icf"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["explode", self.vcf_path, "no_such_file", str(icf_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 2
        assert len(result.stdout) == 0
        assert "'no_such_file' does not exist" in result.stderr
        mocked.assert_not_called()

    @pytest.mark.parametrize(("progress", "flag"), [(True, "-P"), (False, "-Q")])
    @mock.patch("bio2zarr.vcf.explode_init", return_value=FakeWorkSummary(5))
    def test_vcf_dexplode_init(self, mocked, tmp_path, progress, flag):
        runner = ct.CliRunner()
        icf_path = tmp_path / "icf"
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dexplode-init", self.vcf_path, str(icf_path), "-n", "5", flag],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stderr) == 0
        assert list(result.stdout.split()) == ["num_partitions", "5"]
        args = dict(DEFAULT_DEXPLODE_INIT_ARGS)
        args["show_progress"] = progress
        mocked.assert_called_once_with(
            str(icf_path),
            (self.vcf_path,),
            target_num_partitions=5,
            **args,
        )

    @pytest.mark.parametrize("num_partitions", ["-1", "0", "asdf", "1.112"])
    @mock.patch("bio2zarr.vcf.explode_init", return_value=5)
    def test_vcf_dexplode_init_bad_num_partitions(
        self, mocked, tmp_path, num_partitions
    ):
        runner = ct.CliRunner()
        icf_path = tmp_path / "icf"
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dexplode-init", self.vcf_path, str(icf_path), "-n", num_partitions],
            catch_exceptions=False,
        )
        assert result.exit_code == 2
        assert "Invalid value for '-n'" in result.stderr
        mocked.assert_not_called()

    @mock.patch("bio2zarr.vcf.explode_init", return_value=5)
    def test_vcf_dexplode_init_no_partitions(self, mocked, tmp_path):
        runner = ct.CliRunner()
        icf_path = tmp_path / "icf"
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dexplode-init", self.vcf_path, str(icf_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 2
        assert "-n/--num-partitions must currently be specified" in result.stderr
        mocked.assert_not_called()

    @mock.patch("bio2zarr.vcf.explode_partition")
    def test_vcf_dexplode_partition(self, mocked, tmp_path):
        runner = ct.CliRunner()
        icf_path = tmp_path / "icf"
        icf_path.mkdir()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dexplode-partition", str(icf_path), "1"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            str(icf_path), 1, **DEFAULT_DEXPLODE_PARTITION_ARGS
        )

    @mock.patch("bio2zarr.vcf.explode_partition")
    def test_vcf_dexplode_partition_one_based(self, mocked, tmp_path):
        runner = ct.CliRunner()
        icf_path = tmp_path / "icf"
        icf_path.mkdir()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dexplode-partition", str(icf_path), "1", "--one-based"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            str(icf_path), 0, **DEFAULT_DEXPLODE_PARTITION_ARGS
        )

    @mock.patch("bio2zarr.vcf.explode_partition")
    def test_vcf_dexplode_partition_missing_dir(self, mocked, tmp_path):
        runner = ct.CliRunner()
        icf_path = tmp_path / "icf"
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dexplode-partition", str(icf_path), "1"],
            catch_exceptions=False,
        )
        assert result.exit_code == 2
        assert len(result.stdout) == 0
        assert "icf' does not exist" in result.stderr
        mocked.assert_not_called()

    @pytest.mark.parametrize("partition", ["-- -1", "asdf", "1.112"])
    @mock.patch("bio2zarr.vcf.explode_partition")
    def test_vcf_dexplode_partition_bad_partition(self, mocked, tmp_path, partition):
        runner = ct.CliRunner()
        icf_path = tmp_path / "icf"
        icf_path.mkdir()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dexplode-partition", str(icf_path)] + partition.split(),
            catch_exceptions=False,
        )
        assert result.exit_code == 2
        assert "Invalid value for 'PARTITION'" in result.stderr
        assert len(result.stdout) == 0
        mocked.assert_not_called()

    @mock.patch("bio2zarr.vcf.explode_finalise")
    def test_vcf_dexplode_finalise(self, mocked, tmp_path):
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dexplode-finalise", str(tmp_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(str(tmp_path))

    @mock.patch("bio2zarr.vcf.inspect")
    def test_inspect(self, mocked, tmp_path):
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main, ["inspect", str(tmp_path)], catch_exceptions=False
        )
        assert result.exit_code == 0
        assert result.stdout == "\n"
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(str(tmp_path))

    @mock.patch("bio2zarr.vcf.mkschema")
    def test_mkschema(self, mocked, tmp_path):
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            [
                "mkschema",
                str(tmp_path),
                "--variants-chunk-size=3",
                "--samples-chunk-size=4",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        # TODO figure out how to test that we call it with stdout from
        # the CliRunner
        # mocked.assert_called_once_with("path", stdout)
        mocked.assert_called_once()

    @pytest.mark.parametrize(("progress", "flag"), [(True, "-P"), (False, "-Q")])
    @mock.patch("bio2zarr.vcf.encode")
    def test_encode(self, mocked, tmp_path, progress, flag):
        icf_path = tmp_path / "icf"
        icf_path.mkdir()
        zarr_path = tmp_path / "zarr"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["encode", str(icf_path), str(zarr_path), flag],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        args = DEFAULT_ENCODE_ARGS
        args["show_progress"] = progress
        mocked.assert_called_once_with(
            str(icf_path),
            str(zarr_path),
            **args,
        )

    @pytest.mark.parametrize(("progress", "flag"), [(True, "-P"), (False, "-Q")])
    @mock.patch("bio2zarr.vcf.encode_init", return_value=FakeWorkSummary(10))
    def test_dencode_init(self, mocked, tmp_path, progress, flag):
        icf_path = tmp_path / "icf"
        icf_path.mkdir()
        zarr_path = tmp_path / "zarr"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dencode-init", str(icf_path), str(zarr_path), "-n", "10", flag],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert list(result.stdout.split()) == ["num_partitions", "10"]
        assert len(result.stderr) == 0
        args = DEFAULT_DENCODE_INIT_ARGS
        args["show_progress"] = progress
        mocked.assert_called_once_with(
            str(icf_path),
            str(zarr_path),
            target_num_partitions=10,
            **args,
        )

    @mock.patch("bio2zarr.vcf.encode_init", return_value=5)
    def test_vcf_dencode_init_no_partitions(self, mocked, tmp_path):
        runner = ct.CliRunner()
        icf_path = tmp_path / "icf"
        icf_path.mkdir()
        zarr_path = tmp_path / "zarr"
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dencode-init", str(icf_path), str(zarr_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 2
        assert "-n/--num-partitions must currently be specified" in result.stderr
        mocked.assert_not_called()

    @mock.patch("bio2zarr.vcf.encode_partition")
    def test_vcf_dencode_partition(self, mocked, tmp_path):
        runner = ct.CliRunner()
        zarr_path = tmp_path / "zarr"
        zarr_path.mkdir()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dencode-partition", str(zarr_path), "1"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            str(zarr_path), 1, **DEFAULT_DENCODE_PARTITION_ARGS
        )

    @mock.patch("bio2zarr.vcf.encode_partition")
    def test_vcf_dencode_partition_one_based(self, mocked, tmp_path):
        runner = ct.CliRunner()
        zarr_path = tmp_path / "zarr"
        zarr_path.mkdir()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dencode-partition", str(zarr_path), "1", "--one-based"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            str(zarr_path), 0, **DEFAULT_DENCODE_PARTITION_ARGS
        )

    @pytest.mark.parametrize(("progress", "flag"), [(True, "-P"), (False, "-Q")])
    @mock.patch("bio2zarr.vcf.encode_finalise")
    def test_vcf_dencode_finalise(self, mocked, tmp_path, progress, flag):
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["dencode-finalise", str(tmp_path), flag],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        args = DEFAULT_DENCODE_FINALISE_ARGS
        args["show_progress"] = progress
        mocked.assert_called_once_with(str(tmp_path), **args)

    @mock.patch("bio2zarr.vcf.create_index")
    def test_vcf_create_index(self, mocked, tmp_path):
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["create-index", str(tmp_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        args = DEFAULT_CREATE_INDEX_ARGS
        mocked.assert_called_once_with(str(tmp_path), **args)

    @pytest.mark.parametrize(("progress", "flag"), [(True, "-P"), (False, "-Q")])
    @mock.patch("bio2zarr.vcf.convert")
    def test_convert_vcf(self, mocked, progress, flag):
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["convert", self.vcf_path, "zarr_path", flag],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        args = dict(DEFAULT_CONVERT_ARGS)
        args["show_progress"] = progress
        mocked.assert_called_once_with(
            (self.vcf_path,),
            "zarr_path",
            **args,
        )

    @pytest.mark.parametrize("response", ["n", "N", "No"])
    @mock.patch("bio2zarr.vcf.convert")
    def test_vcf_convert_overwrite_zarr_confirm_no(self, mocked, tmp_path, response):
        zarr_path = tmp_path / "zarr"
        zarr_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["convert", self.vcf_path, str(zarr_path)],
            catch_exceptions=False,
            input=response,
        )
        assert result.exit_code == 1
        assert "Aborted" in result.stderr
        mocked.assert_not_called()

    @pytest.mark.parametrize(("progress", "flag"), [(True, "-P"), (False, "-Q")])
    @mock.patch("bio2zarr.plink.convert")
    def test_convert_plink(self, mocked, progress, flag):
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.plink2zarr_main, ["convert", "in", "out", flag], catch_exceptions=False
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        args = dict(DEFAULT_PLINK_CONVERT_ARGS)
        args["show_progress"] = progress
        mocked.assert_called_once_with("in", "out", **args)

    @pytest.mark.parametrize("response", ["y", "Y", "yes"])
    @mock.patch("bio2zarr.vcf.convert")
    def test_vcf_convert_overwrite_zarr_confirm_yes(self, mocked, tmp_path, response):
        zarr_path = tmp_path / "zarr"
        zarr_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["convert", self.vcf_path, str(zarr_path)],
            catch_exceptions=False,
            input=response,
        )
        assert result.exit_code == 0
        assert f"Do you want to overwrite {zarr_path}" in result.stdout
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            (self.vcf_path,), str(zarr_path), **DEFAULT_CONVERT_ARGS
        )

    @pytest.mark.parametrize(("progress", "flag"), [(True, "-P"), (False, "-Q")])
    @mock.patch("bio2zarr.tskit.convert")
    def test_convert_tskit(self, mocked, tmp_path, progress, flag):
        ts_path = "tests/data/tskit/example.trees"
        ts = tskit.load(ts_path)
        model_mapping = ts.map_to_vcf_model()
        zarr_path = tmp_path / "zarr"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.tskit2zarr_main,
            ["convert", ts_path, str(zarr_path), flag],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        args = dict(DEFAULT_TSKIT_CONVERT_ARGS)
        args["show_progress"] = progress
        mocked.assert_called_once_with(
            ts_path,
            str(zarr_path),
            **args,
        )
        assert_vcf_model_mapping_equal(
            mocked.call_args.kwargs["model_mapping"],
            model_mapping,
        )

    @pytest.mark.parametrize("response", ["y", "Y", "yes"])
    @mock.patch("bio2zarr.tskit.convert")
    def test_tskit_convert_overwrite_zarr_confirm_yes(self, mocked, tmp_path, response):
        ts_path = "tests/data/tskit/example.trees"
        ts = tskit.load(ts_path)
        model_mapping = ts.map_to_vcf_model()
        zarr_path = tmp_path / "zarr"
        zarr_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.tskit2zarr_main,
            ["convert", ts_path, str(zarr_path)],
            catch_exceptions=False,
            input=response,
        )
        assert result.exit_code == 0
        assert f"Do you want to overwrite {zarr_path}" in result.stdout
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            ts_path,
            str(zarr_path),
            **DEFAULT_TSKIT_CONVERT_ARGS,
        )
        assert_vcf_model_mapping_equal(
            mocked.call_args.kwargs["model_mapping"],
            model_mapping,
        )

    @pytest.mark.parametrize("response", ["n", "N", "No"])
    @mock.patch("bio2zarr.tskit.convert")
    def test_tskit_convert_overwrite_zarr_confirm_no(self, mocked, tmp_path, response):
        ts_path = "tests/data/tskit/example.trees"
        zarr_path = tmp_path / "zarr"
        zarr_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.tskit2zarr_main,
            ["convert", ts_path, str(zarr_path)],
            catch_exceptions=False,
            input=response,
        )
        assert result.exit_code == 1
        assert "Aborted" in result.stderr
        mocked.assert_not_called()

    @pytest.mark.parametrize("force_arg", ["-f", "--force"])
    @mock.patch("bio2zarr.tskit.convert")
    def test_tskit_convert_overwrite_zarr_force(self, mocked, tmp_path, force_arg):
        ts_path = "tests/data/tskit/example.trees"
        ts = tskit.load(ts_path)
        model_mapping = ts.map_to_vcf_model()
        zarr_path = tmp_path / "zarr"
        zarr_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.tskit2zarr_main,
            ["convert", ts_path, str(zarr_path), force_arg],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            ts_path,
            str(zarr_path),
            **DEFAULT_TSKIT_CONVERT_ARGS,
        )
        assert_vcf_model_mapping_equal(
            mocked.call_args.kwargs["model_mapping"],
            model_mapping,
        )

    @mock.patch("bio2zarr.tskit.convert")
    def test_tskit_convert_with_options(self, mocked, tmp_path):
        ts_path = "tests/data/tskit/example.trees"
        zarr_path = tmp_path / "zarr"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.tskit2zarr_main,
            [
                "convert",
                ts_path,
                str(zarr_path),
                "--contig-id",
                "chr1",
                "--isolated-as-missing",
                "-l",
                "100",
                "-w",
                "50",
                "-p",
                "4",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0

        args, kwargs = mocked.call_args
        assert isinstance(args[0], str)
        assert args[1] == str(zarr_path)
        assert kwargs["variants_chunk_size"] == 100
        assert kwargs["samples_chunk_size"] == 50
        assert kwargs["worker_processes"] == 4
        assert kwargs["model_mapping"].contig_id == "chr1"
        assert kwargs["model_mapping"].isolated_as_missing

    @pytest.mark.parametrize("response", ["y", "Y", "yes"])
    @mock.patch("bio2zarr.plink.convert")
    def test_plink_convert_overwrite_zarr_confirm_yes(self, mocked, tmp_path, response):
        prefix = "tests/data/plink/example"
        zarr_path = tmp_path / "zarr"
        zarr_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.plink2zarr_main,
            ["convert", prefix, str(zarr_path)],
            catch_exceptions=False,
            input=response,
        )
        assert result.exit_code == 0
        assert f"Do you want to overwrite {zarr_path}" in result.stdout
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            prefix,
            str(zarr_path),
            **DEFAULT_PLINK_CONVERT_ARGS,
        )

    @pytest.mark.parametrize("response", ["n", "N", "No"])
    @mock.patch("bio2zarr.plink.convert")
    def test_plink_convert_overwrite_zarr_confirm_no(self, mocked, tmp_path, response):
        prefix = "tests/data/plink/example"
        zarr_path = tmp_path / "zarr"
        zarr_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.plink2zarr_main,
            ["convert", prefix, str(zarr_path)],
            catch_exceptions=False,
            input=response,
        )
        assert result.exit_code == 1
        assert "Aborted" in result.stderr
        mocked.assert_not_called()

    @pytest.mark.parametrize("force_arg", ["-f", "--force"])
    @mock.patch("bio2zarr.plink.convert")
    def test_plink_convert_overwrite_zarr_force(self, mocked, tmp_path, force_arg):
        prefix = "tests/data/plink/example"
        zarr_path = tmp_path / "zarr"
        zarr_path.mkdir()
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.plink2zarr_main,
            ["convert", prefix, str(zarr_path), force_arg],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stdout) == 0
        assert len(result.stderr) == 0
        mocked.assert_called_once_with(
            prefix,
            str(zarr_path),
            **DEFAULT_PLINK_CONVERT_ARGS,
        )


@pytest.mark.skipif(IS_WINDOWS, reason="VCF support requires cyvcf2")
class TestVcfEndToEnd:
    vcf_path = "tests/data/vcf/sample.vcf.gz"

    @pytest.mark.parametrize("one_based", [False, True])
    def test_dexplode(self, tmp_path, one_based):
        icf_path = tmp_path / "icf"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            f"dexplode-init {self.vcf_path} {icf_path} -n 5 --json -Q",
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(result.stderr) == 0
        assert json.loads(result.stdout)["num_partitions"] == 3

        for j in range(3):
            if one_based:
                cmd = f"dexplode-partition {icf_path} {j + 1} --one-based"
            else:
                cmd = f"dexplode-partition {icf_path} {j}"
            result = runner.invoke(cli.vcf2zarr_main, cmd, catch_exceptions=False)
            assert result.exit_code == 0
        result = runner.invoke(
            cli.vcf2zarr_main, f"dexplode-finalise {icf_path}", catch_exceptions=False
        )
        assert result.exit_code == 0
        assert len(result.stderr) == 0

        result = runner.invoke(
            cli.vcf2zarr_main, f"inspect {icf_path}", catch_exceptions=False
        )
        assert result.exit_code == 0
        # Arbitrary check
        assert "CHROM" in result.stdout

    def test_explode(self, tmp_path):
        icf_path = tmp_path / "icf"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            f"explode {self.vcf_path} {icf_path}",
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        result = runner.invoke(
            cli.vcf2zarr_main, f"inspect {icf_path}", catch_exceptions=False
        )
        assert result.exit_code == 0
        # Arbitrary check
        assert "CHROM" in result.stdout

    def test_mkschema(self, tmp_path):
        icf_path = tmp_path / "icf"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            f"explode {self.vcf_path} {icf_path}",
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        result = runner.invoke(
            cli.vcf2zarr_main,
            f"mkschema {icf_path} --variants-chunk-size=3 --samples-chunk-size=2",
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        d = json.loads(result.stdout)
        assert d["dimensions"]["samples"]["chunk_size"] == 2
        assert d["dimensions"]["variants"]["chunk_size"] == 3

    @pytest.mark.parametrize("local_alleles", [False, True])
    def test_mkschema_local_alleles(self, tmp_path, local_alleles):
        icf_path = tmp_path / "icf"
        local_alleles_flag = {True: "--local-alleles", False: "--no-local-alleles"}[
            local_alleles
        ]
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            f"explode {self.vcf_path} {icf_path}",
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        result = runner.invoke(
            cli.vcf2zarr_main,
            f"mkschema {icf_path} {local_alleles_flag}",
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        d = json.loads(result.stdout)
        call_LA_exists = "call_LA" in [f["name"] for f in d["fields"]]
        assert call_LA_exists == local_alleles
        assert (
            "WARNING: Local alleles support is preliminary;" in result.stderr
        ) == local_alleles

    def test_encode(self, tmp_path):
        icf_path = tmp_path / "icf"
        zarr_path = tmp_path / "zarr"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            f"explode {self.vcf_path} {icf_path}",
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        result = runner.invoke(
            cli.vcf2zarr_main, f"encode {icf_path} {zarr_path}", catch_exceptions=False
        )
        assert result.exit_code == 0
        result = runner.invoke(
            cli.vcf2zarr_main, f"inspect {zarr_path}", catch_exceptions=False
        )
        assert result.exit_code == 0
        # Arbitrary check
        assert "variant_position" in result.stdout

    @pytest.mark.parametrize("one_based", [False, True])
    def test_dencode(self, tmp_path, one_based):
        icf_path = tmp_path / "icf"
        zarr_path = tmp_path / "zarr"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            f"explode {self.vcf_path} {icf_path}",
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        result = runner.invoke(
            cli.vcf2zarr_main,
            f"dencode-init {icf_path} {zarr_path} -n 5 --variants-chunk-size=3 --json",
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert json.loads(result.stdout)["num_partitions"] == 3

        for j in range(3):
            if one_based:
                cmd = f"dencode-partition {zarr_path} {j + 1} --one-based"
            else:
                cmd = f"dencode-partition {zarr_path} {j}"
            result = runner.invoke(cli.vcf2zarr_main, cmd, catch_exceptions=False)
            assert result.exit_code == 0

        result = runner.invoke(
            cli.vcf2zarr_main, f"dencode-finalise {zarr_path}", catch_exceptions=False
        )
        assert result.exit_code == 0

        result = runner.invoke(
            cli.vcf2zarr_main, f"inspect {zarr_path}", catch_exceptions=False
        )
        assert result.exit_code == 0
        # Arbitrary check
        assert "variant_position" in result.stdout

    def test_convert(self, tmp_path):
        zarr_path = tmp_path / "zarr"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            f"convert {self.vcf_path} {zarr_path}",
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        result = runner.invoke(
            cli.vcf2zarr_main, f"inspect {zarr_path}", catch_exceptions=False
        )
        assert result.exit_code == 0
        # Arbitrary check
        assert "variant_position" in result.stdout


class TestBadPaths:
    @pytest.mark.parametrize("bad_path", ["PPP", "/dev/no_such_thing"])
    def test_inspect(self, bad_path):
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            f"inspect {bad_path}",
            catch_exceptions=False,
        )
        assert result.exit_code == 2
        assert "Invalid value for" in result.stderr


@pytest.mark.skipif(IS_WINDOWS, reason="VCF support requires cyvcf2")
class TestVcfPartition:
    path = "tests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz"
    paths = (path, "tests/data/vcf/1kg_2020_chrM.vcf.gz")

    def test_num_parts(self):
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcfpartition, [self.path, "-n", "5"], catch_exceptions=False
        )
        assert result.stderr == ""
        assert result.exit_code == 0
        assert list(result.stdout.splitlines()) == [
            "20:60001-278528\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:278529-442368\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:442381-638976\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:638982-819200\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:819201-\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
        ]

    def test_part_size(self):
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcfpartition, [self.path, "-s", "512K"], catch_exceptions=False
        )
        assert result.stderr == ""
        assert result.exit_code == 0
        assert list(result.stdout.splitlines()) == [
            "20:60001-212992\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:213070-327680\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:327695-442368\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:442381-557056\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:557078-688128\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:688129-802816\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:802817-933888\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:933890-\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
        ]

    def test_no_part_spec(self):
        runner = ct.CliRunner()
        result = runner.invoke(cli.vcfpartition, [self.path], catch_exceptions=False)
        assert result.exit_code != 0
        assert result.stdout == ""
        assert len(result.stderr) > 0

    def test_no_args(self):
        runner = ct.CliRunner()
        result = runner.invoke(cli.vcfpartition, [], catch_exceptions=False)
        assert result.exit_code != 0
        assert result.stdout == ""
        assert len(result.stderr) > 0

    def test_num_parts_multiple_vcfs(self):
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcfpartition, [*self.paths, "-n", "5"], catch_exceptions=False
        )
        assert result.stderr == ""
        assert result.exit_code == 0
        assert list(result.stdout.splitlines()) == [
            "20:60001-540672\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:540674-\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "chrM:26-\ttests/data/vcf/1kg_2020_chrM.vcf.gz",
        ]

    def test_part_size_multiple_vcfs(self):
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcfpartition, [*self.paths, "-s", "512K"], catch_exceptions=False
        )
        assert result.stderr == ""
        assert result.exit_code == 0
        assert list(result.stdout.splitlines()) == [
            "20:60001-212992\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:213070-327680\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:327695-442368\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:442381-557056\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:557078-688128\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:688129-802816\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:802817-933888\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "20:933890-\ttests/data/vcf/NA12878.prod.chr20snippet.g.vcf.gz",
            "chrM:26-\ttests/data/vcf/1kg_2020_chrM.vcf.gz",
        ]


class TestZipOutput:
    vcf_path = "tests/data/vcf/sample.vcf.gz"

    @pytest.mark.skipif(IS_WINDOWS, reason="VCF support requires cyvcf2")
    def test_vcf2zarr_convert_zip(self, tmp_path):
        zip_path = tmp_path / "sample.vcz.zip"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["convert", self.vcf_path, str(zip_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert zip_path.exists()
        # The intermediate directory should have been removed
        assert not zip_path.with_suffix("").exists()
        root = zarr.open(zarr.storage.ZipStore(zip_path, mode="r"), mode="r")
        assert "variant_position" in root
        assert "sample_id" in root

    @pytest.mark.skipif(IS_WINDOWS, reason="VCF support requires cyvcf2")
    def test_vcf2zarr_encode_zip(self, tmp_path):
        icf_path = tmp_path / "icf"
        zip_path = tmp_path / "sample.vcz.zip"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["explode", self.vcf_path, str(icf_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["encode", str(icf_path), str(zip_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert zip_path.exists()
        root = zarr.open(zarr.storage.ZipStore(zip_path, mode="r"), mode="r")
        assert "variant_position" in root

    def test_plink2zarr_convert_zip(self, tmp_path):
        plink_path = "tests/data/plink/example"
        zip_path = tmp_path / "sample.vcz.zip"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.plink2zarr_main,
            ["convert", plink_path, str(zip_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert zip_path.exists()
        root = zarr.open(zarr.storage.ZipStore(zip_path, mode="r"), mode="r")
        assert "variant_position" in root

    def test_plink2zarr_convert_force_onto_existing_zip(self, tmp_path):
        # Before core.remove_path() handled files, this failed with
        # NotADirectoryError and left a .DELETING file behind.
        plink_path = "tests/data/plink/example"
        zip_path = tmp_path / "sample.vcz.zip"
        zip_path.write_text("existing data")
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.plink2zarr_main,
            ["convert", plink_path, str(zip_path), "--force"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        root = zarr.open(zarr.storage.ZipStore(zip_path, mode="r"), mode="r")
        assert "variant_position" in root
        assert list(tmp_path.glob("*.DELETING")) == []

    def test_tskit2zarr_convert_zip(self, tmp_path):
        ts_path = "tests/data/tskit/example.trees"
        zip_path = tmp_path / "sample.vcz.zip"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.tskit2zarr_main,
            ["convert", ts_path, str(zip_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert zip_path.exists()
        root = zarr.open(zarr.storage.ZipStore(zip_path, mode="r"), mode="r")
        assert "variant_position" in root

    @pytest.mark.skipif(IS_WINDOWS, reason="VCF support requires cyvcf2")
    def test_vcf2zarr_inspect_zip(self, tmp_path):
        zip_path = tmp_path / "sample.vcz.zip"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["convert", self.vcf_path, str(zip_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        result = runner.invoke(
            cli.vcf2zarr_main,
            ["inspect", str(zip_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "variant_position" in result.output
        assert "sample_id" in result.output


class TestTskitEndToEnd:
    def test_convert(self, tmp_path):
        ts_path = "tests/data/tskit/example.trees"
        zarr_path = tmp_path / "zarr"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.tskit2zarr_main,
            f"convert {ts_path} {zarr_path}",
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        result = runner.invoke(
            cli.vcf2zarr_main, f"inspect {zarr_path}", catch_exceptions=False
        )
        assert result.exit_code == 0
        # Arbitrary check
        assert "variant_position" in result.stdout


class TestPlinkEndToEnd:
    def test_convert(self, tmp_path):
        ts_path = "tests/data/plink/example"
        zarr_path = tmp_path / "zarr"
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.plink2zarr_main,
            f"convert {ts_path} {zarr_path}",
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        result = runner.invoke(
            cli.vcf2zarr_main, f"inspect {zarr_path}", catch_exceptions=False
        )
        assert result.exit_code == 0
        # Arbitrary check
        assert "variant_position" in result.stdout


@pytest.mark.parametrize(
    ("command", "input_path"),
    [
        (cli.plink2zarr_main, "tests/data/plink/example"),
        (cli.tskit2zarr_main, "tests/data/tskit/example.trees"),
    ],
)
def test_conversion_memory_budget(tmp_path, command, input_path):
    runner = ct.CliRunner()
    output_default = tmp_path / "default"
    output_bounded = tmp_path / "bounded"

    for output, flags in [
        (output_default, []),
        (output_bounded, ["--max-memory", "20M"]),
    ]:
        result = runner.invoke(
            command,
            ["convert", input_path, str(output), *flags],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output

    default = zarr.open_group(output_default, mode="r")
    bounded = zarr.open_group(output_bounded, mode="r")
    assert set(default.array_keys()) == set(bounded.array_keys())
    for name in default.array_keys():
        np.testing.assert_array_equal(default[name][:], bounded[name][:])

    result = runner.invoke(
        command, ["convert", input_path, str(tmp_path / "invalid"), "-M", "invalid"]
    )
    assert result.exit_code != 0
    assert "Failed to parse" in str(result.exception)
    tiny = runner.invoke(
        command, ["convert", input_path, str(tmp_path / "small"), "-M", "1B"]
    )
    assert tiny.exit_code != 0
    assert isinstance(tiny.exception, ValueError)
    assert "memory" in str(tiny.exception).lower()


@pytest.mark.parametrize(
    "cmd",
    [
        main.bio2zarr,
        cli.vcf2zarr_main,
        cli.plink2zarr_main,
        cli.vcfpartition,
        cli.tskit2zarr_main,
    ],
)
def test_version(cmd):
    runner = ct.CliRunner()
    result = runner.invoke(cmd, ["--version"], catch_exceptions=False)
    s = f"version {provenance.__version__}\n"
    assert result.stdout.endswith(s)


def test_main_entry_point():
    """Test that 'bio2zarr' console script entry point works without
    import errors (e.g. stdlib module shadowing)."""
    runner = ct.CliRunner()
    result = runner.invoke(main.bio2zarr, ["--help"], catch_exceptions=False)
    assert result.exit_code == 0
    assert "vcf2zarr" in result.stdout
    assert "plink2zarr" in result.stdout
    assert "tskit2zarr" in result.stdout
    assert "vcfpartition" in result.stdout
    assert "zipzarr" in result.stdout


def _make_sample_zarr(path):
    root = zarr.open(store=path, mode="w", zarr_format=2)
    root.attrs["test_attr"] = "hello"
    root.create_array("data", data=np.array([1, 2, 3]))


class TestZipZarr:
    def test_zip_roundtrip(self, tmp_path):
        src = tmp_path / "store.zarr"
        zip_path = tmp_path / "store.zip"
        out = tmp_path / "store-out.zarr"
        _make_sample_zarr(src)

        runner = ct.CliRunner()
        result = runner.invoke(
            cli.zipzarr,
            [str(src), str(zip_path), "-k"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert zip_path.exists()
        assert src.exists()

        result = runner.invoke(
            cli.zipzarr,
            ["-u", "-k", str(zip_path), str(out)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert zip_path.exists()
        root = zarr.open(store=out, mode="r")
        assert root.attrs["test_attr"] == "hello"
        np.testing.assert_array_equal(root["data"][:], [1, 2, 3])

    def test_zip_refuses_overwrite(self, tmp_path):
        src = tmp_path / "store.zarr"
        zip_path = tmp_path / "store.zip"
        _make_sample_zarr(src)
        zip_path.write_bytes(b"existing")

        runner = ct.CliRunner()
        result = runner.invoke(cli.zipzarr, [str(src), str(zip_path)])
        assert result.exit_code != 0
        assert "already exists" in result.stderr
        assert zip_path.read_bytes() == b"existing"
        assert src.exists()

    def test_zip_force_overwrites(self, tmp_path):
        src = tmp_path / "store.zarr"
        zip_path = tmp_path / "store.zip"
        _make_sample_zarr(src)
        zip_path.write_bytes(b"existing")

        runner = ct.CliRunner()
        result = runner.invoke(
            cli.zipzarr,
            [str(src), str(zip_path), "--force", "-k"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert zip_path.read_bytes() != b"existing"
        assert src.exists()

    def test_unzip_force_overwrites_dir(self, tmp_path):
        src = tmp_path / "store.zarr"
        zip_path = tmp_path / "store.zip"
        out = tmp_path / "store-out.zarr"
        _make_sample_zarr(src)
        out.mkdir()
        (out / "stale").write_text("stale")

        runner = ct.CliRunner()
        runner.invoke(cli.zipzarr, [str(src), str(zip_path), "-k"])
        result = runner.invoke(
            cli.zipzarr,
            ["-u", "-k", str(zip_path), str(out), "--force"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert not (out / "stale").exists()

    @pytest.mark.parametrize("flag", ["-P", "-Q"])
    def test_progress_flag(self, tmp_path, flag):
        src = tmp_path / "store.zarr"
        zip_path = tmp_path / "store.zip"
        _make_sample_zarr(src)
        runner = ct.CliRunner()
        result = runner.invoke(
            cli.zipzarr,
            [str(src), str(zip_path), flag, "-k"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert zip_path.exists()

    def test_zip_default_dest_appends_zip(self, tmp_path):
        src = tmp_path / "store.zarr"
        _make_sample_zarr(src)
        runner = ct.CliRunner()
        result = runner.invoke(cli.zipzarr, [str(src), "-k"], catch_exceptions=False)
        assert result.exit_code == 0
        assert (tmp_path / "store.zarr.zip").exists()

    def test_zip_default_deletes_source(self, tmp_path):
        src = tmp_path / "store.zarr"
        _make_sample_zarr(src)
        runner = ct.CliRunner()
        result = runner.invoke(cli.zipzarr, [str(src)], catch_exceptions=False)
        assert result.exit_code == 0
        assert not src.exists()
        assert (tmp_path / "store.zarr.zip").exists()

    def test_zip_keep_preserves_source(self, tmp_path):
        src = tmp_path / "store.zarr"
        _make_sample_zarr(src)
        runner = ct.CliRunner()
        result = runner.invoke(cli.zipzarr, [str(src), "-k"], catch_exceptions=False)
        assert result.exit_code == 0
        assert src.exists()
        assert (tmp_path / "store.zarr.zip").exists()

    def test_unzip_default_dest_strips_zip(self, tmp_path):
        src = tmp_path / "store.zarr"
        zip_path = tmp_path / "store.zarr.zip"
        _make_sample_zarr(src)
        runner = ct.CliRunner()
        runner.invoke(cli.zipzarr, [str(src), str(zip_path), "--force"])  # deletes src
        assert not src.exists()
        assert zip_path.exists()

        result = runner.invoke(
            cli.zipzarr, ["-u", str(zip_path)], catch_exceptions=False
        )
        assert result.exit_code == 0
        assert not zip_path.exists()
        root = zarr.open(store=src, mode="r")
        assert root.attrs["test_attr"] == "hello"
        np.testing.assert_array_equal(root["data"][:], [1, 2, 3])

    def test_unzip_keep_preserves_zip(self, tmp_path):
        src = tmp_path / "store.zarr"
        zip_path = tmp_path / "store.zarr.zip"
        _make_sample_zarr(src)
        runner = ct.CliRunner()
        runner.invoke(cli.zipzarr, [str(src), str(zip_path), "-k"])
        assert zip_path.exists()
        shutil.rmtree(src)

        result = runner.invoke(
            cli.zipzarr, ["-u", "-k", str(zip_path)], catch_exceptions=False
        )
        assert result.exit_code == 0
        assert zip_path.exists()
        assert src.exists()

    def test_unzip_default_dest_requires_zip_suffix(self, tmp_path):
        bin_path = tmp_path / "store.bin"
        bin_path.write_bytes(b"not a zip")
        runner = ct.CliRunner()
        result = runner.invoke(cli.zipzarr, ["-u", str(bin_path)])
        assert result.exit_code != 0
        assert "does not end in .zip" in result.stderr
        assert bin_path.exists()
