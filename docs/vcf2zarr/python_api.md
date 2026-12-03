(sec-vcf2zarr-python-api)=
# Python API

Basic usage:
```python
import bio2zarr.vcf as v2z

v2z.convert([vcf_path], vcz_path)
```

To convert directly to an in-memory Zarr store (without writing to disk):
```python
root = v2z.convert([vcf_path])
```

To convert to a zip archive:
```python
root = v2z.convert([vcf_path], "output.vcz.zip")
```

The returned Zarr group is opened read-only by default. Pass `mode="r+"`
to update arrays in a directory or an in-memory group. Zip archives remain
read-only. Leave `worker_processes=0` to run in the current process, or pass
a positive number to use worker processes for both decomposing the input VCF
and encoding the output Zarr.

```{include} ../_includes/chunk-sizing.md.inc
```

For example, to convert with explicit chunk sizes:

```python
root = v2z.convert([vcf_path], vcz_path, variants_chunk_size=500, samples_chunk_size=200)
```

## API reference

```{eval-rst}

.. autofunction:: bio2zarr.vcf.convert

```
