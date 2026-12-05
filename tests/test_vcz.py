import json
import sys

import numpy as np
import numpy.testing as nt
import pandas as pd
import pytest
import xarray.testing as xt
import zarr

if sys.platform == "win32":
    pytest.skip("Not supported on Windows", allow_module_level=True)
else:
    import pysam

from bio2zarr import core, vcz, zarr_utils
from bio2zarr import vcf as vcf_mod
from bio2zarr.zarr_utils import STRING_ITEMSIZE, get_compressor_config
from tests.utils import load_dataset


@pytest.fixture(scope="module")
def vcf_file():
    return "tests/data/vcf/sample.vcf.gz"


@pytest.fixture(scope="module")
def icf_path(vcf_file, tmp_path_factory):
    out = tmp_path_factory.mktemp("data") / "example.exploded"
    vcf_mod.explode(out, [vcf_file])
    return out


@pytest.fixture(scope="module")
def schema_path(icf_path, tmp_path_factory):
    out = tmp_path_factory.mktemp("data") / "example.schema.json"
    with open(out, "w") as f:
        vcf_mod.mkschema(icf_path, f)
    return out


@pytest.fixture(scope="module")
def schema(schema_path):
    with open(schema_path) as f:
        a = vcz.VcfZarrSchema.fromjson(f.read())
        return a


@pytest.fixture(scope="module")
def local_alleles_schema(icf_path, tmp_path_factory):
    # FIXME: this is stupid way of getting a test fixture, should
    # be much easier.
    out = tmp_path_factory.mktemp("data") / "example.schema.json"
    with open(out, "w") as f:
        vcf_mod.mkschema(icf_path, f, local_alleles=True)
    with open(out) as f:
        return vcz.VcfZarrSchema.fromjson(f.read())


@pytest.fixture(scope="module")
def zarr_path(icf_path, tmp_path_factory):
    out = tmp_path_factory.mktemp("data") / "example.zarr"
    vcf_mod.encode(icf_path, out)
    return out


class TestEncodeMaxMemory:
    @pytest.mark.parametrize(
        ("arg", "expected"),
        [
            (1, 1),
            (100.01, 100.01),
            ("1k", 1000),
            ("1KiB", 1024),
            ("1K", 1000),
            ("1MiB", 1024**2),
            ("1GiB", 1024**3),
            (None, 2**63),
        ],
    )
    def test_parser(self, arg, expected):
        assert core.parse_max_memory(arg) == expected

    @pytest.mark.parametrize("max_memory", [-1, 0, 1, "100 bytes"])
    def test_not_enough_memory(self, tmp_path, icf_path, max_memory):
        zarr_path = tmp_path / "zarr"
        with pytest.raises(ValueError, match="Insufficient memory"):
            vcf_mod.encode(icf_path, zarr_path, max_memory=max_memory)

    @pytest.mark.parametrize("max_memory", ["630KiB", "1000KiB"])
    def test_not_enough_memory_for_two(
        self, tmp_path, icf_path, zarr_path, caplog, max_memory
    ):
        other_zarr_path = tmp_path / "zarr"
        with caplog.at_level("WARNING"):
            vcf_mod.encode(
                icf_path,
                other_zarr_path,
                max_memory=max_memory,
                worker_processes=2,
                samples_chunk_size=1000,
                variants_chunk_size=10_000,
            )
        assert "Limiting number of workers to 1 to keep within" in caplog.text
        ds1 = load_dataset(zarr_path)
        ds2 = load_dataset(other_zarr_path)
        xt.assert_equal(ds1, ds2)


class TestJsonVersions:
    @pytest.mark.parametrize("version", ["0.1", "1.0", "xxxxx", 0.2])
    def test_zarr_schema_mismatch(self, schema, version):
        d = schema.asdict()
        d["format_version"] = version
        with pytest.raises(ValueError, match="Zarr schema format version mismatch"):
            vcz.VcfZarrSchema.fromdict(d)

    @pytest.mark.parametrize("version", ["0.0", "1.0", "xxxxx", 0.1])
    def test_exploded_metadata_mismatch(self, tmpdir, icf_path, version):
        with open(icf_path / "metadata.json") as f:
            d = json.load(f)

        d["format_version"] = version
        with pytest.raises(
            ValueError, match="Intermediate columnar metadata format version mismatch"
        ):
            vcf_mod.IcfMetadata.fromdict(d)

    @pytest.mark.parametrize("version", ["0.0", "1.0", "xxxxx", 0.1])
    def test_encode_metadata_mismatch(self, tmpdir, icf_path, version):
        zarr_path = tmpdir / "zarr"
        vcf_mod.encode_init(icf_path, zarr_path, 1)
        with open(zarr_path / "wip" / "metadata.json") as f:
            d = json.load(f)
        d["format_version"] = version
        with pytest.raises(ValueError, match="VcfZarrWriter format version mismatch"):
            vcz.VcfZarrWriterMetadata.fromdict(d)


class TestSchemaChunkSize:
    @pytest.mark.parametrize(
        ("samples_chunk_size", "variants_chunk_size"),
        [
            (1, 2),
            (2, 1),
            (3, 5),
        ],
    )
    def test_chunk_sizes(self, icf_path, samples_chunk_size, variants_chunk_size):
        icf = vcf_mod.IntermediateColumnarFormat(icf_path)
        schema = icf.generate_schema(
            variants_chunk_size=variants_chunk_size,
            samples_chunk_size=samples_chunk_size,
        )
        assert schema.dimensions["samples"].chunk_size == samples_chunk_size
        assert schema.dimensions["variants"].chunk_size == variants_chunk_size
        found = 0
        for field in schema.fields:
            assert field.dimensions[0] == "variants"
            assert field.get_chunks(schema)[0] == variants_chunk_size
            if "samples" in field.dimensions:
                dim = field.dimensions.index("samples")
                assert field.get_chunks(schema)[dim] == samples_chunk_size
                found += 1
        assert found > 0

    def test_default_chunk_size(self, icf_path):
        icf = vcf_mod.IntermediateColumnarFormat(icf_path)
        schema = icf.generate_schema()
        assert schema.dimensions["samples"].chunk_size == 3
        assert schema.dimensions["variants"].chunk_size == 9


class TestSchemaJsonRoundTrip:
    def assert_json_round_trip(self, schema):
        schema2 = vcz.VcfZarrSchema.fromjson(schema.asjson())
        assert schema == schema2

    def test_generated_no_changes(self, icf_path):
        icf = vcf_mod.IntermediateColumnarFormat(icf_path)
        self.assert_json_round_trip(icf.generate_schema())

    def test_generated_no_fields(self, icf_path):
        icf = vcf_mod.IntermediateColumnarFormat(icf_path)
        schema = icf.generate_schema()
        schema.fields.clear()
        self.assert_json_round_trip(schema)

    def test_generated_change_dtype(self, icf_path):
        icf = vcf_mod.IntermediateColumnarFormat(icf_path)
        schema = icf.generate_schema()
        schema.field_map()["variant_position"].dtype = "i8"
        self.assert_json_round_trip(schema)

    def test_generated_change_compressor(self, icf_path):
        icf = vcf_mod.IntermediateColumnarFormat(icf_path)
        schema = icf.generate_schema()
        schema.field_map()["variant_position"].compressor = {"cname": "FAKE"}
        self.assert_json_round_trip(schema)


class TestSchemaEncode:
    @pytest.mark.parametrize(
        ("cname", "clevel", "shuffle"), [("lz4", 1, 0), ("zlib", 7, 1), ("zstd", 4, 2)]
    )
    def test_codec(self, tmp_path, icf_path, cname, clevel, shuffle):
        icf = vcf_mod.IntermediateColumnarFormat(icf_path)
        schema = icf.generate_schema()
        field_changed = False
        for array_spec in schema.fields:
            if array_spec.compressor is not None:
                array_spec.compressor["cname"] = cname
                array_spec.compressor["clevel"] = clevel
                array_spec.compressor["shuffle"] = shuffle
                field_changed = True
        assert field_changed
        schema_path = tmp_path / "schema"
        with open(schema_path, "w") as f:
            f.write(schema.asjson())
        root = vcf_mod.encode(icf_path, schema_path=schema_path)
        for array_spec in schema.fields:
            a = root[array_spec.name]
            if array_spec.compressor is not None:
                config = get_compressor_config(a)
                assert config["cname"] == cname
                assert config["clevel"] == clevel
                assert config["shuffle"] == shuffle

    @pytest.mark.parametrize("dtype", ["i4", "i8"])
    def test_genotype_dtype(self, tmp_path, icf_path, dtype):
        icf = vcf_mod.IntermediateColumnarFormat(icf_path)
        schema = icf.generate_schema()
        schema.field_map()["call_genotype"].dtype = dtype
        schema_path = tmp_path / "schema"
        with open(schema_path, "w") as f:
            f.write(schema.asjson())
        root = vcf_mod.encode(icf_path, schema_path=schema_path)
        assert root["call_genotype"].dtype == dtype

    @pytest.mark.parametrize("dtype", ["i4", "i8"])
    def test_region_index_dtype(self, tmp_path, icf_path, dtype):
        icf = vcf_mod.IntermediateColumnarFormat(icf_path)
        schema = icf.generate_schema()
        schema.field_map()["variant_position"].dtype = dtype
        schema_path = tmp_path / "schema"
        with open(schema_path, "w") as f:
            f.write(schema.asjson())
        root = vcf_mod.encode(icf_path, schema_path=schema_path)
        assert root["variant_position"].dtype == dtype
        assert root["region_index"].dtype == dtype


def get_field_dict(a_schema, name):
    d = a_schema.asdict()
    for field in d["fields"]:
        if field["name"] == name:
            return field


class TestChunkNbytes:
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("call_genotype", 54),  # 9 * 3 * 2 * 1
            ("call_genotype_phased", 27),
            ("call_genotype_mask", 54),
            ("variant_position", 36),  # 9 * 4
            ("variant_H2", 9),
            ("variant_AC", 18),  # 9 * 2
            ("variant_AA", 9 * STRING_ITEMSIZE),
            ("variant_allele", 9 * 4 * STRING_ITEMSIZE),
        ],
    )
    def test_example_schema(self, schema, field, value):
        field = schema.field_map()[field]
        assert field.get_chunk_nbytes(schema) == value

    def test_chunk_size(self, icf_path, tmp_path):
        store = vcf_mod.IntermediateColumnarFormat(icf_path)
        schema = store.generate_schema(samples_chunk_size=2, variants_chunk_size=3)
        fields = schema.field_map()
        assert fields["call_genotype"].get_chunk_nbytes(schema) == 3 * 2 * 2
        assert fields["variant_position"].get_chunk_nbytes(schema) == 3 * 4
        assert fields["variant_AC"].get_chunk_nbytes(schema) == 3 * 2


class TestValidateSchema:
    @pytest.mark.parametrize("size", [2**31, 2**31 + 1, 2**32])
    def test_chunk_too_large(self, schema, size):
        schema = vcz.VcfZarrSchema.fromdict(schema.asdict())
        # Remove other fields as they trigger the error before
        schema.fields = [schema.field_map()["variant_H2"]]
        field = schema.field_map()["variant_H2"]
        schema.dimensions[field.dimensions[-1]].size = size
        schema.dimensions[field.dimensions[-1]].chunk_size = size
        with pytest.raises(ValueError, match="Field variant_H2 chunks are too large"):
            schema.validate()

    @pytest.mark.parametrize("dtype", ["f2", "f4", "f8"])
    def test_valid_float_dtype(self, schema, dtype):
        schema = vcz.VcfZarrSchema.fromdict(schema.asdict())
        field = schema.field_map()["variant_H2"]
        schema.fields = [field]
        field.dtype = dtype
        schema.validate()

    def test_invalid_dtype(self, schema):
        schema = vcz.VcfZarrSchema.fromdict(schema.asdict())
        field = schema.field_map()["variant_H2"]
        schema.fields = [field]
        field.dtype = "f3"
        with pytest.raises(ValueError, match="invalid dtype"):
            schema.validate()

    @pytest.mark.skipif(
        not hasattr(np, "float128"), reason="float128 not available on this platform"
    )
    def test_unsupported_float_dtype(self, schema):
        schema = vcz.VcfZarrSchema.fromdict(schema.asdict())
        field = schema.field_map()["variant_H2"]
        schema.fields = [field]
        field.dtype = "float128"
        with pytest.raises(ValueError, match="unsupported float dtype"):
            schema.validate()

    @pytest.mark.parametrize(
        "dtype", ["i1", "i2", "i4", "i8", "f2", "f4", "f8", "bool", "U1", "T"]
    )
    def test_valid_dtype(self, schema, dtype):
        schema = vcz.VcfZarrSchema.fromdict(schema.asdict())
        field = schema.field_map()["variant_H2"]
        schema.fields = [field]
        field.dtype = dtype
        schema.validate()

    @pytest.mark.parametrize("dtype", ["u1", "u2", "u4", "u8"])
    def test_unsupported_unsigned_int_dtype(self, schema, dtype):
        schema = vcz.VcfZarrSchema.fromdict(schema.asdict())
        field = schema.field_map()["variant_H2"]
        schema.fields = [field]
        field.dtype = dtype
        with pytest.raises(ValueError, match="unsupported dtype"):
            schema.validate()

    @pytest.mark.parametrize("dtype", ["i16", "int128"])
    def test_unsupported_int_width(self, schema, dtype):
        # numpy has no integer wider than 8 bytes, so these resolve to
        # invalid rather than unsupported dtypes.
        schema = vcz.VcfZarrSchema.fromdict(schema.asdict())
        field = schema.field_map()["variant_H2"]
        schema.fields = [field]
        field.dtype = dtype
        with pytest.raises(ValueError, match="invalid dtype"):
            schema.validate()

    @pytest.mark.parametrize("dtype", ["U2", "U5", "U10", "S1", "S4"])
    def test_unsupported_string_dtype(self, schema, dtype):
        schema = vcz.VcfZarrSchema.fromdict(schema.asdict())
        field = schema.field_map()["variant_H2"]
        schema.fields = [field]
        field.dtype = dtype
        with pytest.raises(ValueError, match="unsupported dtype"):
            schema.validate()

    @pytest.mark.parametrize("dtype", ["complex64", "complex128", "datetime64[s]"])
    def test_unsupported_dtype(self, schema, dtype):
        schema = vcz.VcfZarrSchema.fromdict(schema.asdict())
        field = schema.field_map()["variant_H2"]
        schema.fields = [field]
        field.dtype = dtype
        with pytest.raises(ValueError, match="unsupported dtype"):
            schema.validate()

    @pytest.mark.parametrize("size", [2**31 - 1, 2**30])
    def test_chunk_not_too_large(self, schema, size):
        schema = vcz.VcfZarrSchema.fromdict(schema.asdict())
        schema.fields = [schema.field_map()["variant_H2"]]
        field = schema.field_map()["variant_H2"]
        schema.dimensions[field.dimensions[-1]].size = size
        schema.dimensions[field.dimensions[-1]].chunk_size = size
        schema.validate()


class TestDefaultSchema:
    def test_format_version(self, schema):
        assert schema.format_version == vcz.ZARR_SCHEMA_FORMAT_VERSION

    def test_chunk_size(self, schema):
        assert schema.dimensions["samples"].chunk_size == 3
        assert schema.dimensions["variants"].chunk_size == 9

    def test_variant_contig(self, schema):
        assert get_field_dict(schema, "variant_contig") == {
            "name": "variant_contig",
            "dtype": "i1",
            "dimensions": ("variants",),
            "description": "An identifier from the reference genome or an "
            "angle-bracketed ID string pointing to a contig in the assembly file",
            "source": None,
            "compressor": None,
            "filters": None,
        }

    def test_call_genotype(self, schema):
        assert get_field_dict(schema, "call_genotype") == {
            "name": "call_genotype",
            "dtype": "i1",
            "dimensions": ("variants", "samples", "ploidy"),
            "description": "",
            "source": None,
            "compressor": {
                "id": "blosc",
                "cname": "zstd",
                "clevel": 7,
                "shuffle": 2,
                "blocksize": 0,
            },
            "filters": None,
        }

    def test_call_genotype_mask(self, schema):
        assert get_field_dict(schema, "call_genotype_mask") == {
            "name": "call_genotype_mask",
            "dtype": "bool",
            "dimensions": ("variants", "samples", "ploidy"),
            "description": "",
            "source": None,
            "compressor": {
                "id": "blosc",
                "cname": "zstd",
                "clevel": 7,
                "shuffle": 2,
                "blocksize": 0,
            },
            "filters": None,
        }

    def test_call_genotype_phased(self, schema):
        assert get_field_dict(schema, "call_genotype_mask") == {
            "name": "call_genotype_mask",
            "dtype": "bool",
            "dimensions": ("variants", "samples", "ploidy"),
            "description": "",
            "source": None,
            "compressor": {
                "id": "blosc",
                "cname": "zstd",
                "clevel": 7,
                "shuffle": 2,
                "blocksize": 0,
            },
            "filters": None,
        }

    def test_call_GQ(self, schema):
        assert get_field_dict(schema, "call_GQ") == {
            "name": "call_GQ",
            "dtype": "i1",
            "dimensions": ("variants", "samples"),
            "description": "Genotype Quality",
            "source": "FORMAT/GQ",
            "compressor": None,
            "filters": None,
        }


class TestLocalAllelesDefaultSchema:
    def test_differences(self, schema, local_alleles_schema):
        assert len(schema.fields) == len(local_alleles_schema.fields) - 1
        non_local = [f for f in local_alleles_schema.fields if f.name != "call_LA"]
        assert schema.fields == non_local

    def test_call_LA(self, local_alleles_schema):
        d = get_field_dict(local_alleles_schema, "call_LA")
        assert d == {
            "source": None,
            "name": "call_LA",
            "dtype": "i1",
            "dimensions": ("variants", "samples", "local_alleles"),
            "description": (
                "0-based indices into REF+ALT, indicating which alleles"
                " are relevant (local) for the current sample"
            ),
            "compressor": None,
            "filters": None,
        }


class TestVcfDescriptions:
    @pytest.mark.parametrize(
        ("field", "description"),
        [
            ("variant_NS", "Number of Samples With Data"),
            ("variant_AN", "Total number of alleles in called genotypes"),
            (
                "variant_AC",
                "Allele count in genotypes, for each ALT allele, "
                "in the same order as listed",
            ),
            ("variant_DP", "Total Depth"),
            ("variant_AF", "Allele Frequency"),
            ("variant_AA", "Ancestral Allele"),
            ("variant_DB", "dbSNP membership, build 129"),
            ("variant_H2", "HapMap2 membership"),
            ("call_GQ", "Genotype Quality"),
            ("call_DP", "Read Depth"),
            ("call_HQ", "Haplotype Quality"),
        ],
    )
    def test_fields(self, schema, field, description):
        assert schema.field_map()[field].description == description


class TestVcfZarrWriterExample:
    arrays = (
        "variant_contig",
        "variant_filter",
        "variant_id",
        "variant_AA",
        "variant_AC",
        "variant_AF",
        "variant_AN",
        "variant_DB",
        "variant_DP",
        "variant_H2",
        "variant_NS",
        "variant_position",
        "variant_quality",
        "variant_allele",
        "call_DP",
        "call_GQ",
        "call_genotype",
        "call_genotype_phased",
        "call_genotype_mask",
        "call_HQ",
    )

    @pytest.mark.parametrize(
        ("field", "expected"),
        [
            (
                "AD",
                [
                    [[11, -2], [10, 12], [-2, -2]],
                    [[-1, -2], [-1, -1], [-2, -2]],
                    [[-2, -2], [-1, -2], [-2, -2]],
                    [[11, -2], [-1, -2], [-2, -2]],
                    [[11, -2], [10, -2], [-2, -2]],
                    [[11, -2], [10, 12], [-2, -2]],
                ],
            ),
            (
                "PL",
                [
                    [[2, -2, -2], [0, 3, 5], [-2, -2, -2]],
                    [[-1, -2, -2], [-1, -1, -1], [-2, -2, -2]],
                    [[-2, -2, -2], [-1, -2, -2], [-2, -2, -2]],
                    [[2, -2, -2], [-1, -2, -2], [-2, -2, -2]],
                    [[2, -2, -2], [0, -2, -2], [-2, -2, -2]],
                    [[2, -2, -2], [0, 3, 5], [-2, -2, -2]],
                ],
            ),
        ],
    )
    def test_local_allele_missing_and_short_fields(self, field, expected):
        root = vcf_mod.convert(
            ["tests/data/vcf/local.vcf.gz"],
            worker_processes=0,
            local_alleles=True,
            variants_chunk_size=2,
            samples_chunk_size=2,
        )
        nt.assert_array_equal(
            root["call_LA"][:], np.tile([[1, -2], [0, 2], [-2, -2]], (6, 1, 1))
        )
        nt.assert_array_equal(root[f"call_L{field}"][:], expected)
        assert f"call_{field}" not in root

    def test_init_paths(self, icf_path, tmp_path):
        zarr_path = tmp_path / "x.zarr"
        assert not zarr_path.exists()
        summary = vcf_mod.encode_init(icf_path, zarr_path, 7, variants_chunk_size=3)
        assert summary.num_partitions == 3
        assert zarr_path.exists()
        wip_path = zarr_path / "wip"
        assert wip_path.exists()
        wip_partitions_path = wip_path / "partitions"
        assert wip_partitions_path.exists()
        wip_arrays_path = wip_path / "arrays"
        assert wip_arrays_path.exists()
        for name in self.arrays:
            array_path = wip_arrays_path / name
            assert array_path.exists()
        with open(wip_path / "metadata.json") as f:
            d = json.loads(f.read())
            # Basic test
            assert len(d["partitions"]) == 3

    def test_finalise_paths(self, icf_path, tmp_path):
        zarr_path = tmp_path / "x.zarr"
        assert not zarr_path.exists()
        summary = vcf_mod.encode_init(icf_path, zarr_path, 7, variants_chunk_size=3)
        wip_path = zarr_path / "wip"
        assert wip_path.exists()
        for j in range(summary.num_partitions):
            vcf_mod.encode_partition(zarr_path, j)
            assert (wip_path / "partitions" / f"p{j}").exists()
        vcf_mod.encode_finalise(zarr_path)
        assert zarr_path.exists()
        assert not wip_path.exists()

    def test_finalise_no_partitions_fails(self, icf_path, tmp_path):
        zarr_path = tmp_path / "x.zarr"
        vcf_mod.encode_init(icf_path, zarr_path, 3, variants_chunk_size=3)
        with pytest.raises(
            FileNotFoundError, match="Partitions not encoded: \\[0, 1, 2\\]"
        ):
            vcf_mod.encode_finalise(zarr_path)

    @pytest.mark.parametrize("partition", [0, 1, 2])
    def test_finalise_missing_partition_fails(self, icf_path, tmp_path, partition):
        zarr_path = tmp_path / "x.zarr"
        vcf_mod.encode_init(icf_path, zarr_path, 3, variants_chunk_size=3)
        for j in range(3):
            if j != partition:
                vcf_mod.encode_partition(zarr_path, j)
        with pytest.raises(
            FileNotFoundError, match=f"Partitions not encoded: \\[{partition}\\]"
        ):
            vcf_mod.encode_finalise(zarr_path)

    @pytest.mark.parametrize("partition", [0, 1, 2])
    def test_encode_partition(self, icf_path, tmp_path, partition):
        zarr_path = tmp_path / "x.zarr"
        vcf_mod.encode_init(icf_path, zarr_path, 3, variants_chunk_size=3)
        partition_path = zarr_path / "wip" / "partitions" / f"p{partition}"
        assert not partition_path.exists()
        vcf_mod.encode_partition(zarr_path, partition)
        assert partition_path.exists()

    def test_double_encode_partition(self, icf_path, tmp_path, caplog):
        def dir_size(p):
            return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())

        partition = 1
        zarr_path = tmp_path / "x.zarr"
        vcf_mod.encode_init(icf_path, zarr_path, 3, variants_chunk_size=3)
        partition_path = zarr_path / "wip" / "partitions" / f"p{partition}"
        assert not partition_path.exists()
        vcf_mod.encode_partition(zarr_path, partition)
        assert partition_path.exists()
        size = dir_size(partition_path)
        assert size > 0
        with caplog.at_level("WARNING"):
            vcf_mod.encode_partition(zarr_path, partition)
        assert "Removing existing partition at" in caplog.text
        assert partition_path.exists()
        assert dir_size(partition_path) == size

    @pytest.mark.parametrize("partition", [-1, 3, 100])
    def test_encode_partition_out_of_range(self, icf_path, tmp_path, partition):
        zarr_path = tmp_path / "x.zarr"
        vcf_mod.encode_init(icf_path, zarr_path, 3, variants_chunk_size=3)
        with pytest.raises(ValueError, match="Partition index not in the valid range"):
            vcf_mod.encode_partition(zarr_path, partition)


class TestClobberFixedFields:
    def generate_vcf(self, path, info_field=None, format_field=None, num_rows=1):
        with open(path, "w") as out:
            print("##fileformat=VCFv4.2", file=out)
            print('##FILTER=<ID=PASS,Description="All filters passed">', file=out)
            print("##contig=<ID=1>", file=out)
            if info_field is not None:
                print(
                    f'##INFO=<ID={info_field},Number=1,Type=Float,Description="">',
                    file=out,
                )
            if format_field is not None:
                print(
                    f'##FORMAT=<ID={format_field},Number=1,Type=Float,Description="">',
                    file=out,
                )
            header = "\t".join(
                ["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"]
            )
            print(header, file=out)
            for k in range(num_rows):
                pos = str(k + 1)
                print("\t".join(["1", pos, "A", "T", ".", ".", ".", "."]), file=out)

        # print(open(path).read())
        # This also compresses the input file
        pysam.tabix_index(str(path), preset="vcf")

    @pytest.mark.parametrize(
        "field",
        [
            "contig",
            "id",
            "id_mask",
            "position",
            "allele",
            "filter",
            "quality",
        ],
    )
    def test_variant_fields(self, tmp_path, field):
        vcf_file = tmp_path / "test.vcf"
        self.generate_vcf(vcf_file, info_field=field)
        with pytest.raises(ValueError, match=f"INFO field name.*{field}"):
            vcf_mod.explode(tmp_path / "x.icf", [tmp_path / "test.vcf.gz"])

    @pytest.mark.parametrize(
        "field",
        [
            "genotype",
            "genotype_phased",
            "genotype_mask",
        ],
    )
    def test_call_fields(self, tmp_path, field):
        vcf_file = tmp_path / "test.vcf"
        self.generate_vcf(vcf_file, format_field=field)
        with pytest.raises(ValueError, match=f"FORMAT field name.*{field}"):
            vcf_mod.explode(tmp_path / "x.icf", [tmp_path / "test.vcf.gz"])


class TestInspect:
    def test_icf(self, icf_path):
        df = pd.DataFrame(vcf_mod.inspect(icf_path))
        assert sorted(list(df)) == sorted(
            [
                "name",
                "type",
                "chunks",
                "size",
                "compressed",
                "max_n",
                "min_val",
                "max_val",
            ]
        )
        nt.assert_array_equal(
            sorted(df["name"].values),
            sorted(
                [
                    "CHROM",
                    "POS",
                    "QUAL",
                    "ID",
                    "FILTERS",
                    "REF",
                    "ALT",
                    "rlen",
                    "INFO/NS",
                    "INFO/AN",
                    "INFO/AC",
                    "INFO/DP",
                    "INFO/AF",
                    "INFO/AA",
                    "INFO/DB",
                    "INFO/H2",
                    "FORMAT/GT",
                    "FORMAT/GQ",
                    "FORMAT/DP",
                    "FORMAT/HQ",
                ]
            ),
        )

    def test_vcz(self, zarr_path):
        df = pd.DataFrame(vcf_mod.inspect(zarr_path))
        cols = [
            "name",
            "dtype",
            "stored",
            "size",
            "ratio",
            "nchunks",
            "chunk_size",
            "avg_chunk_stored",
            "shape",
            "chunk_shape",
            "compressor",
            "filters",
        ]
        assert sorted(list(df)) == sorted(cols)
        fields = [
            "/call_genotype",
            "/call_HQ",
            "/call_genotype_mask",
            "/call_GQ",
            "/call_DP",
            "/call_genotype_phased",
            "/variant_allele",
            "/variant_AC",
            "/variant_AF",
            "/region_index",
            "/variant_filter",
            "/variant_id",
            "/variant_contig",
            "/variant_AA",
            "/variant_quality",
            "/variant_position",
            "/variant_AN",
            "/variant_length",
            "/variant_NS",
            "/variant_DB",
            "/variant_DP",
            "/variant_H2",
            "/sample_id",
            "/variant_id_mask",
            "/filter_id",
            "/filter_description",
            "/contig_id",
        ]
        nt.assert_array_equal(sorted(df["name"]), sorted(fields))

    def test_vcz_zip(self, zarr_path, tmp_path):
        zip_path = tmp_path / "sample.vcz.zip"
        zarr_utils.zip_zarr(zarr_path, zip_path)
        df_dir = pd.DataFrame(vcf_mod.inspect(zarr_path))
        df_zip = pd.DataFrame(vcf_mod.inspect(zip_path))
        assert sorted(list(df_zip)) == sorted(list(df_dir))
        nt.assert_array_equal(sorted(df_zip["name"]), sorted(df_dir["name"]))

    @pytest.mark.parametrize("bad_path", ["/NO_WAY", "TTTTTT"])
    def test_no_such_path(self, bad_path):
        with pytest.raises(ValueError, match=f"Path not found: {bad_path}"):
            vcf_mod.inspect(bad_path)

    @pytest.mark.parametrize("path", ["./", "tests/data/vcf/sample.vcf.gz"])
    def test_unknown_format(self, path):
        with pytest.raises(ValueError, match="not in ICF or VCF Zarr format"):
            vcf_mod.inspect(path)


class TestSchemaDefaults:
    def test_default_compressor_and_filters(self, schema):
        assert "compressor" in schema.defaults
        assert schema.defaults["compressor"] == zarr_utils.DEFAULT_COMPRESSOR_CONFIG
        assert "filters" in schema.defaults
        assert schema.defaults["filters"] == []

    def test_custom_defaults(self, icf_path):
        custom_defaults = {
            "compressor": {"id": "blosc", "cname": "lz4", "clevel": 3, "shuffle": 1},
            "filters": [{"id": "delta", "dtype": "<i4"}],
        }

        schema = vcz.VcfZarrSchema(
            format_version=vcz.ZARR_SCHEMA_FORMAT_VERSION,
            fields=[],
            dimensions={},
            defaults=custom_defaults,
        )

        assert schema.defaults == custom_defaults

    def test_partial_defaults(self, icf_path):
        # Only specify compressor
        schema1 = vcz.VcfZarrSchema(
            format_version=vcz.ZARR_SCHEMA_FORMAT_VERSION,
            fields=[],
            dimensions={},
            defaults={"compressor": {"id": "blosc", "cname": "zlib", "clevel": 5}},
        )
        assert schema1.defaults["compressor"] == {
            "id": "blosc",
            "cname": "zlib",
            "clevel": 5,
        }
        assert schema1.defaults["filters"] == []

        # Only specify filters
        schema2 = vcz.VcfZarrSchema(
            format_version=vcz.ZARR_SCHEMA_FORMAT_VERSION,
            fields=[],
            dimensions={},
            defaults={"filters": [{"id": "delta"}]},
        )
        assert schema2.defaults["compressor"] == zarr_utils.DEFAULT_COMPRESSOR_CONFIG
        assert schema2.defaults["filters"] == [{"id": "delta"}]

    def test_defaults_with_encode(self, icf_path, tmp_path):
        zarr_path = tmp_path / "zarr"

        # Create schema with custom defaults
        icf = vcf_mod.IntermediateColumnarFormat(icf_path)
        schema = icf.generate_schema()

        # Set custom defaults
        schema.defaults = {
            "compressor": {"id": "blosc", "cname": "lz4", "clevel": 3, "shuffle": 1},
            "filters": [],
        }

        # Save schema to file for use with encode
        schema_path = tmp_path / "custom_defaults_schema.json"
        with open(schema_path, "w") as f:
            f.write(schema.asjson())

        # Encode using the schema with custom defaults
        vcf_mod.encode(icf_path, zarr_path, schema_path=schema_path)

        # Check that arrays use the default compressor when not overridden
        root = zarr.open(zarr_path)
        for array_spec in schema.fields:
            if array_spec.compressor is None:
                # This array should use the default compressor
                a = root[array_spec.name]
                config = get_compressor_config(a)
                assert config["cname"] == "lz4"
                assert config["clevel"] == 3
                assert config["shuffle"] == 1


class TestVcfZarrDimension:
    def test_dimension_initialization(self):
        dim1 = vcz.VcfZarrDimension(size=100, chunk_size=20)
        assert dim1.size == 100
        assert dim1.chunk_size == 20

    def test_unchunked(self):
        dim = vcz.VcfZarrDimension.unchunked(50)
        assert dim.size == 50
        assert dim.chunk_size == 50

    def test_unchunked_zero_size(self):
        dim = vcz.VcfZarrDimension.unchunked(0)
        assert dim.size == 0
        assert dim.chunk_size == 1

    def test_asdict(self):
        dim1 = vcz.VcfZarrDimension(size=100, chunk_size=101)
        assert dim1.asdict() == {"size": 100, "chunk_size": 101}

    def test_fromdict(self):
        dim2 = vcz.VcfZarrDimension.fromdict({"size": 75, "chunk_size": 25})
        assert dim2.size == 75
        assert dim2.chunk_size == 25

    def test_json_serialization(self, icf_path):
        icf = vcf_mod.IntermediateColumnarFormat(icf_path)
        schema = icf.generate_schema(variants_chunk_size=42, samples_chunk_size=24)

        schema_json = schema.asjson()
        schema2 = vcz.VcfZarrSchema.fromjson(schema_json)

        assert schema2.dimensions["variants"].size == schema.dimensions["variants"].size
        assert schema2.dimensions["variants"].chunk_size == 42
        assert schema2.dimensions["samples"].chunk_size == 24

        assert isinstance(schema2.dimensions["variants"], vcz.VcfZarrDimension)
        assert isinstance(schema2.dimensions["samples"], vcz.VcfZarrDimension)


class TestDimensionSizes:
    data_path = "tests/data/vcf/field_type_combos.vcf.gz"

    @pytest.fixture(scope="class")
    def icf(self, tmp_path_factory):
        out = tmp_path_factory.mktemp("data") / "example.exploded"
        return vcf_mod.explode(out, [self.data_path])

    @pytest.fixture(scope="class")
    def schema(self, icf):
        return icf.generate_schema()

    @pytest.mark.parametrize(
        ("vcf_number", "dimensions", "field"),
        [
            ("A", "alt_alleles", "FORMAT/FIA"),
            ("R", "alleles", "FORMAT/FIR"),
            ("G", "genotypes", "FORMAT/FIG"),
        ],
    )
    def test_max_number_exceeds_dimension_size(
        self, icf, schema, vcf_number, dimensions, field
    ):
        vcf_field = icf.fields[field].vcf_field
        assert vcf_field.vcf_number == vcf_number
        # this should not fail
        vcz.ZarrArraySpec.from_field(vcf_field, schema)

        # change max number to be bigger than that allowed by vcf number
        max_number = schema.dimensions[dimensions].size + 1
        vcf_field.summary.max_number = max_number

        # creating an array spec should now fail
        with pytest.raises(
            ValueError, match=f"Max number of values {max_number} exceeds max"
        ):
            vcz.ZarrArraySpec.from_field(vcf_field, schema)


class TestStandardDimensions:
    @pytest.mark.parametrize(
        ("size", "chunk_size", "expected_chunk_size"),
        [
            (0, None, 1),
            (0, 100, 100),
            (1, 1, 1),
            (1, None, 1),
            (1, 10, 10),
            (1_001, None, 1_000),
            (10**9, None, 1_000),
            (999, None, 999),
            (1, 100_000, 100_000),
        ],
    )
    def test_variants(self, size, chunk_size, expected_chunk_size):
        dims = vcz.standard_dimensions(
            variants_size=size, variants_chunk_size=chunk_size, samples_size=0
        )
        assert dims["variants"] == vcz.VcfZarrDimension(size, expected_chunk_size)

    @pytest.mark.parametrize(
        ("size", "chunk_size", "expected_chunk_size"),
        [
            (0, None, 1),
            (0, 100, 100),
            (1, 1, 1),
            (1, None, 1),
            (1, 10, 10),
            (10_001, None, 10_000),
            (10**9, None, 10_000),
            (9_999, None, 9_999),
            (1, 100_000, 100_000),
        ],
    )
    def test_samples(self, size, chunk_size, expected_chunk_size):
        dims = vcz.standard_dimensions(
            variants_size=0, samples_size=size, samples_chunk_size=chunk_size
        )
        assert dims["samples"] == vcz.VcfZarrDimension(size, expected_chunk_size)

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            (
                {"variants_size": 1, "samples_size": 1, "alleles_size": 2},
                {
                    "variants": {"size": 1, "chunk_size": 1},
                    "samples": {"size": 1, "chunk_size": 1},
                    "alleles": {"size": 2, "chunk_size": 2},
                    "alt_alleles": {"size": 1, "chunk_size": 1},
                },
            ),
            (
                {"variants_size": 0, "samples_size": 1, "alleles_size": 1},
                {
                    "variants": {"size": 0, "chunk_size": 1},
                    "samples": {"size": 1, "chunk_size": 1},
                    "alleles": {"size": 1, "chunk_size": 1},
                },
            ),
            (
                {"variants_size": 0, "samples_size": 1, "alleles_size": 0},
                {
                    "variants": {"size": 0, "chunk_size": 1},
                    "samples": {"size": 1, "chunk_size": 1},
                    "alleles": {"size": 0, "chunk_size": 1},
                },
            ),
            (
                {"variants_size": 0, "samples_size": 1, "filters_size": 2},
                {
                    "variants": {"size": 0, "chunk_size": 1},
                    "samples": {"size": 1, "chunk_size": 1},
                    "filters": {"size": 2, "chunk_size": 2},
                },
            ),
        ],
    )
    def test_examples(self, kwargs, expected):
        dims = {k: v.asdict() for k, v in vcz.standard_dimensions(**kwargs).items()}
        assert dims == expected

    @pytest.mark.parametrize("field", ["ploidy", "genotypes"])
    @pytest.mark.parametrize("size", [0, 1, 2])
    def test_simple_fields(self, field, size):
        dims = vcz.standard_dimensions(
            samples_size=1, variants_size=1, **{f"{field}_size": size}
        )
        assert dims[field].asdict() == {"size": size, "chunk_size": max(1, size)}


def test_create_index_errors(tmp_path):
    root = zarr.open(tmp_path)
    root["foobar"] = np.array([1, 2, 3])
    vzw = vcz.VcfZarrWriter(
        None,
        tmp_path,
    )
    with pytest.raises(ValueError, match="Cannot create index"):
        vzw.create_index()


def _create_test_zarr(path):
    """Create a minimal zarr store at path for testing."""
    root = zarr.open(store=path, mode="w", zarr_format=2)
    root.attrs["test_attr"] = "hello"
    root.create_array("data", data=np.array([1, 2, 3]))
    return root


class TestOpenZarr:
    def test_directory_path(self, tmp_path):
        zarr_path = tmp_path / "store"
        with vcz.open_zarr(zarr_path) as zr:
            assert zr.dir == zarr_path
            assert zr.root is None
            _create_test_zarr(zr.dir)
        assert zr.root is not None
        assert zr.root.attrs["test_attr"] == "hello"
        nt.assert_array_equal(zr.root["data"][:], [1, 2, 3])

    def test_zip_path(self, tmp_path):
        zip_path = tmp_path / "store.zip"
        sibling = tmp_path / "store"
        sibling.mkdir()
        with vcz.open_zarr(zip_path) as zr:
            assert zr.dir != sibling
            _create_test_zarr(zr.dir)
        assert zip_path.exists()
        assert sibling.is_dir()
        assert not zr.dir.exists()
        assert isinstance(zr.root.store, zarr.storage.ZipStore)
        nt.assert_array_equal(zr.root["data"][:], [1, 2, 3])

    @pytest.mark.parametrize("existing", [False, True])
    def test_zip_failure_leaves_no_partial_archive(
        self, tmp_path, monkeypatch, existing
    ):
        path = tmp_path / "store.zip"
        if existing:
            path.write_bytes(b"original")

        def fail_pack(directory, archive, *, show_progress):
            assert directory.exists()
            assert show_progress
            archive.write_bytes(b"partial")
            raise RuntimeError("packing failed")

        monkeypatch.setattr(zarr_utils, "zip_zarr", fail_pack)
        with pytest.raises(RuntimeError, match="packing failed"):  # noqa PT012
            with vcz.open_zarr(path, force=existing, show_progress=True) as zr:
                _create_test_zarr(zr.dir)
        assert list(tmp_path.iterdir()) == ([path] if existing else [])
        if existing:
            assert path.read_bytes() == b"original"

    def test_zip_existing_output_requires_force(self, tmp_path):
        path = tmp_path / "store.zip"
        path.touch()
        with pytest.raises(ValueError, match="already exists"):  # noqa PT012
            with vcz.open_zarr(path):
                pytest.fail("Existing output was accepted")
        with vcz.open_zarr(path, force=True) as zr:
            _create_test_zarr(zr.dir)
        nt.assert_array_equal(zr.root["data"][:], [1, 2, 3])

    def test_zip_encoding_failure_preserves_existing_archive(self, tmp_path):
        path = tmp_path / "store.zip"
        path.write_bytes(b"original")
        with pytest.raises(RuntimeError, match="encoding failed"):  # noqa PT012
            with vcz.open_zarr(path, force=True) as zr:
                _create_test_zarr(zr.dir)
                raise RuntimeError("encoding failed")
        assert path.read_bytes() == b"original"
        assert list(tmp_path.iterdir()) == [path]

    def test_none_path(self):
        with vcz.open_zarr(None) as zr:
            assert zr.dir.parent.exists()
            _create_test_zarr(zr.dir)
        assert isinstance(zr.root.store, zarr.storage.MemoryStore)
        nt.assert_array_equal(zr.root["data"][:], [1, 2, 3])

    def test_none_path_temp_dir_cleaned_up(self):
        with vcz.open_zarr(None) as zr:
            temp_parent = zr.dir.parent
            _create_test_zarr(zr.dir)
        assert not temp_parent.exists()

    def test_mode_parameter(self, tmp_path):
        zarr_path = tmp_path / "store"
        with vcz.open_zarr(zarr_path, mode="r+") as zr:
            _create_test_zarr(zr.dir)
        assert not zr.root.read_only


@pytest.mark.parametrize("suffix", ["", ".zip"])
@pytest.mark.parametrize("zip_output", [None, True, False])
@pytest.mark.parametrize("operation", ["encode", "convert"])
def test_vcf_zip_override(tmp_path, suffix, zip_output, operation):
    vcf_path = tmp_path / "toy.vcf"
    vcf_path.write_text(
        "##fileformat=VCFv4.3\n"
        "##contig=<ID=synthetic,length=100>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "synthetic\t7\t.\tA\tG\t30\tPASS\t.\n"
    )
    path = tmp_path / f"output{suffix}"
    if operation == "encode":
        icf = tmp_path / "toy.icf"
        vcf_mod.explode(icf, [vcf_path], worker_processes=0)
        root = vcf_mod.encode(icf, path, zip_output=zip_output, worker_processes=0)
    else:
        root = vcf_mod.convert(
            [vcf_path], path, zip_output=zip_output, worker_processes=0
        )
    is_zip = suffix == ".zip" if zip_output is None else zip_output
    assert path.is_file() is is_zip
    assert isinstance(root.store, zarr.storage.ZipStore) is is_zip
    expected = vcf_mod.convert([vcf_path], worker_processes=0)
    assert set(root.array_keys()) == set(expected.array_keys())
    for name in expected.array_keys():
        nt.assert_array_equal(root[name][:], expected[name][:])
    root.store.close()
