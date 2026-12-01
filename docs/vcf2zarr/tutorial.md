---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Bash
  language: bash
  name: bash
---
(sec-vcf2zarr-tutorial)=
# Tutorial

This is a step-by-step tutorial showing you how to convert your
VCF data into Zarr format. There's three different ways to
convert your data, basically providing different levels of
convenience and flexibility corresponding to what you might
need for small, intermediate and large datasets.

:::{warning}
The documentation of vcf2zarr is under development, and 
some bits are more polished than others. This "tutorial"
is experimental, and will likely evolve into a slightly
different format in the near future. It is 
a work in progress and incomplete. The 
{ref}`sec-vcf2zarr-cli-ref` should be complete
and authoritative, however.
:::


## Small dataset

The simplest way to convert VCF data to Zarr is to use the
{ref}`vcf2zarr convert<cmd-vcf2zarr-convert>` command:

:::{tip}
Hit the play button to see the process in action!
:::
<div id="vcf2zarr_convert"></div>
<script>
AsciinemaPlayer.create('../_static/vcf2zarr_convert.cast',
   document.getElementById('vcf2zarr_convert'), {
   cols:80,
   rows:12
});
</script>


This converts the input VCF file to the output ``sample.vcz``
Zarr data in a single pass. The Zarr dataset is stored in the
file system, and you can have a look around using the usual
tools:

```{code-cell}
ls sample.vcz
```

Each of the directories corresponds to an array in Zarr, or
one of the fields in your VCF. The chunk data for each
of these arrays is then stored hierarchically within
these directories:

```{code-cell}
find sample.vcz -maxdepth 2 -type d | sort
```

You can get a better idea of what's being stored and the sizes
of the different fields using the 
{ref}`vcf2zarr inspect<cmd-vcf2zarr-inspect>` command:

```{code-cell}
vcf2zarr inspect sample.vcz
```

The ``stored`` and ``size`` columns here are important, and tell you 
how much storage space is being used by the compressed chunks,
and the full size of the uncompressed array. The ``ratio`` 
column is the ratio of these two values, with large numbers 
indicating a high compression ration. In this example 
the compression ratios are less than one because the compressed
chunks are *larger* than the actual arrays. This is because it's 
a tiny example, with only 9 variants and 3 samples (see the ``shape``
column), so, for example ``call_genotype`` is only 54 bytes.


(sec-vcf2zarr-tutorial-medium-dataset)=
## Medium dataset

Conversion in ``vcf2zarr`` is a two step process. First we convert the VCF(s) to 
an "intermediate columnar format" (ICF), and then use this as the basis of 
generating the final Zarr. 

:::{important}
We would recommend using this two-step process for all but the smallest datasets.
:::

In the simplest case, we just call two commands instead of one:
<div id="vcf2zarr_explode"></div>
<script>
AsciinemaPlayer.create('../_static/vcf2zarr_explode.cast',
   document.getElementById('vcf2zarr_explode'), {
   cols:80,
   rows:12
});
</script>

:::{tip}
Both the {ref}`explode<cmd-vcf2zarr-explode>` 
and
{ref}`encode<cmd-vcf2zarr-encode>` 
commands allow you to perform the
conversion in parallel using the  ``-p/--worker-processes`` option.
:::

The ICF form gives us useful information about the VCF data, and can help us to 
decide some of the finer details of the final Zarr encoding. We can also run
{ref}`vcf2zarr inspect<cmd-vcf2zarr-inspect>` command on an ICF:

```{code-cell}
vcf2zarr inspect sample.icf
```

This tells us about the fields found in the input VCF, and provides details 
about their data type, raw and compressed size, the maximum dimension of a value
and the maximum and minimum values observed in the field. These extreme values
are use to determine the width of integer types in the final Zarr encoding. 
The defaults can be overridden by generating a "storage schema" 
using the {ref}`vcf2zarr mkschema<cmd-vcf2zarr-mkschema>` command on an ICF:

```{code-cell}
vcf2zarr mkschema sample.icf > sample.schema.json
head -n 20 sample.schema.json
```

We've displayed the first 20 lines here so you can get a feel for the JSON format.
The [jq](https://jqlang.github.io/jq/) tool provides a useful way of manipulating
these schemas. Let's look at the schema for just the ``call_genotype``
field, for example:

```{code-cell}
jq '.fields[] | select(.name == "call_genotype")' < sample.schema.json
```

If we wanted to trade-off file size for better decoding performance
we could turn off the shuffle option here (which is set to 2, for 
Blosc BitShuffle). This can be done by loading the ``sample.schema.json``
file into your favourite editor, and changing the value "2" to "0".

:::{todo}
There is a lot going on here. It would be good to give some specific
instructions for how to do this using jq. We would also want to 
explain the numbers provided for shuffle, as well as links to the 
Blosc documentation.
Better mechanisms for updating schemas via a Python API would be 
a useful addition here.
:::

The ``dtype`` of a field can also be edited. Float fields default to ``f4``
(32-bit, matching the VCF source) and may be set to ``f2`` (16-bit) to save
space or ``f8`` (64-bit). Note that ``f2`` is lossy: precision is reduced and
values larger than about 65504 overflow to infinity. ``f8`` adds no precision
over the ``f4`` source.

A common thing we might want to do is to drop some fields entirely
from the final Zarr, either because they are too big and unwieldy 
in the standard encoding (e.g. ``call_PL``) or we just don't 
want them.

Suppose here wanted to drop the ``FORMAT/HQ``/``call_HQ`` field. This 
can be done using ``jq`` like:

```{code-cell}
vcf2zarr mkschema sample.icf \
| jq 'del(.fields[] | select(.name == "call_HQ"))' > sample_noHQ.schema.json 
```
Then we can use the updated schema as input to ``encode``:


<!-- FIXME shouldn't need to do this, but currently the execution model is very --> 
<!-- fragile. -->
<!-- https://github.com/sgkit-dev/bio2zarr/issues/238 -->
```{code-cell}
:tags: [remove-cell]
rm -fR sample_noHQ.vcz
```

```{code-cell}
vcf2zarr encode sample.icf -Qs sample_noHQ.schema.json sample_noHQ.vcz
```
:::{tip}
Use the ``-Q/--no-progress`` flag to suppress progress bars.
:::

We can then ``inspect`` to see that there is no ``call_HQ`` array in the output:

```{code-cell}
vcf2zarr inspect sample_noHQ.vcz
```

:::{tip}
Use the ``max-variants-chunks`` option to encode the first few chunks of your 
dataset while doing these kinds of schema tuning operations!
:::

## Large dataset

The {ref}`explode<cmd-vcf2zarr-explode>` 
and {ref}`encode<cmd-vcf2zarr-encode>` commands have powerful features for 
conversion on a single machine, and can take full advantage of large servers
with many cores. Current biobank scale datasets, however, are so large that 
we must go a step further and *distribute* computations over a cluster. 
Vcf2zarr provides some low-level utilities that allow you to do this, that should 
be compatible with any cluster scheduler. 

The distributed commands are split into three phases:

- **init <num_partitions>**: Initialise the computation, setting up the data structures needed
for the bulk computation to be split into ``num_partitions`` independent partitions
- **partition <j>**: perform the computation of partition ``j``
- **finalise**: Complete the full process.

When performing large-scale computations like this on a cluster, errors and job
failures are essentially inevitable, and the commands are resilient to various
failure modes.

Let's go through the example above using the distributed commands. First, we 
{ref}`dexplode-init<cmd-vcf2zarr-dexplode-init>` to create an ICF directory:

```{code-cell}
:tags: [remove-cell]
rm -fR sample-dist.icf
```
```{code-cell}
vcf2zarr dexplode-init sample.vcf.gz sample-dist.icf -n 5 -Q
```

Here we requested 5 partitions. The output of ``dexplode-init`` reports
the **actual** number as ``num_partitions``. Use that value when dispatching
jobs. In this example, the VCF index allows only 3 partitions.


Once ``dexplode-init`` is done and we know how many partitions we have,
we need to call 
{ref}`dexplode-partition<cmd-vcf2zarr-dexplode-partition>` this number of times:

```{code-cell}
vcf2zarr dexplode-partition sample-dist.icf 0
vcf2zarr dexplode-partition sample-dist.icf 1
vcf2zarr dexplode-partition sample-dist.icf 2
```

To run these commands in parallel, use one of the
{ref}`scheduler examples<sec-vcf2zarr-schedulers>` below.

Run {ref}`dexplode-finalise<cmd-vcf2zarr-dexplode-finalise>` after all explode
partitions have completed successfully.
```{code-cell}
vcf2zarr dexplode-finalise sample-dist.icf
```

Use {ref}`dencode-init<cmd-vcf2zarr-dencode-init>` to initialise the Zarr store.

```bash
vcf2zarr dencode-init sample-dist.icf sample-dist.vcz -n 5 --variants-chunk-size 3
```

Use the ``num_partitions`` reported by ``dencode-init`` to dispatch
{ref}`dencode-partition<cmd-vcf2zarr-dencode-partition>` jobs. The encode count
depends on the number of variant chunks and can differ from the explode count.
``dencode-init`` also reports a rough lower bound on memory per partition.
Run {ref}`dencode-finalise<cmd-vcf2zarr-dencode-finalise>` after all encode jobs
have completed successfully.

```bash
vcf2zarr dencode-finalise sample-dist.vcz
```

(sec-vcf2zarr-schedulers)=
### Scheduling partition jobs

After initialising a stage, set ``partitions`` to the ``num_partitions``
reported for that stage. In the explode example, the ICF store has three
partitions.

```bash
partitions=3
command=dexplode-partition
store=sample-dist.icf
```

For encode, use the Zarr store and the partition count from ``dencode-init``.

```bash
partitions=3
command=dencode-partition
store=sample-dist.vcz
```

Use one of the following dispatch methods per stage. For cluster jobs,
submit from a shared working directory with the input and output paths
accessible to all workers and ``vcf2zarr`` on their ``PATH``.

#### xargs

This command runs partition IDs from 0 through ``partitions - 1`` with up to
two processes on one machine.

```bash
seq 0 "$((partitions - 1))" | xargs -n 1 -P 2 vcf2zarr "$command" "$store"
```

For ordinary single-machine conversions, ``explode`` and ``encode`` provide
parallelism through their ``--worker-processes`` option.

#### LSF

Save the following as ``vcf2zarr-lsf.sh``. The ``--one-based`` option maps
``LSB_JOBINDEX=1`` to the first partition. See the
[LSF job array documentation](https://www.ibm.com/docs/en/spectrum-lsf/10.1.0?topic=administration-job-arrays).

```bash
#!/usr/bin/env bash
vcf2zarr "$1" "$2" "$LSB_JOBINDEX" --one-based
```

```bash
bsub -J "vcf2zarr[1-$partitions]" bash vcf2zarr-lsf.sh "$command" "$store"
```

#### Slurm

Save the following as ``vcf2zarr-slurm.sh``. The array starts at zero, so
the script passes the job's array index directly as the partition ID. See the
[Slurm job array documentation](https://slurm.schedmd.com/job_array.html).

```bash
#!/usr/bin/env bash
vcf2zarr "$1" "$2" "$SLURM_ARRAY_TASK_ID"
```

```bash
sbatch --array="0-$((partitions - 1))" vcf2zarr-slurm.sh "$command" "$store"
```
