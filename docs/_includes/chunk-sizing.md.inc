## Chunk sizes

`variants_chunk_size` sets the number of variants per chunk along the
variant axis. `samples_chunk_size` sets the number of samples per chunk
along the sample axis. Arrays with both axes, such as `call_genotype`,
use both sizes. An array such as `variant_position` uses only the
variant chunk size.

Omit either argument to let the converter choose a size for that axis.
The defaults are capped at 1,000 variants and 10,000 samples per chunk,
and use the axis length for smaller, non-empty datasets.
