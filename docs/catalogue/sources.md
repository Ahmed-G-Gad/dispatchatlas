# Data sources

This page lists the sources of the benchmark data that DispatchAtlas reads or
restates: instances, bounds, published makespans, platform values, and failure laws.
Each entry says what the library holds or reads, whether a file or a value is inside
the package, the place and the version, the terms of use as the source states them,
and a digest where the library pins one.

The versions and the terms were read on 24 December 2026, unless an entry gives
another date. "None found" means that the pages named in the entry state no terms of
use. It says nothing about what the source allows. Terms change, so read them at the source
before you pass on a file or a value.

| Source | Inside the package | Terms the source states |
| --- | --- | --- |
| [WfCommons recipes](#wfcommons-recipes) | the names of nine recipes and one measured number for each | GNU LGPL, version 3 |
| [WfCommons instances](#wfcommons-instances) | nothing | GNU LGPL, version 3 |
| [WorkflowSim files](#workflowsim-files) | the names, sizes, and digests of 22 files, and no file | several statements that differ |
| [Alibaba 2018 cluster trace](#alibaba-2018-cluster-trace) | nothing | use for research or study |
| [Azure machines of two testbeds](#azure-machines-of-two-testbeds) | core counts, bandwidths, and latencies | CC BY 4.0 for the versions read |
| [Default platform](#default-platform) | values that are a choice of this library | no source |
| [Failure Trace Archive](#failure-trace-archive) | the parameters of eight fitted laws | none found beside a line on copyright |
| [OR-Library](#or-library) | the seeds of 260 instances and the bounds of 60 | MIT licence, with its own notice |
| [ScheduleOpt benchmarks](#scheduleopt-benchmarks) | 80 instance files and the bounds of 160 instances | CC BY-SA 4.0 |
| [Optimizizer](#optimizizer) | the bounds of 160 instances | none found |
| [Bounds from two articles](#bounds-from-two-articles) | the bounds of 50 instances | the terms of the publishers |
| [Results from three articles](#results-from-three-articles) | the makespans of three methods on 65 instances | the terms of the publishers |
| [Flexible job shops](#flexible-job-shops) | nothing | none found |
| [PSPLIB](#psplib) | nothing | none found |

## Workflows

### WfCommons recipes

- **Use**: `generate_workflow` runs the WfChef recipes of the package
  `wfcommons`, which the extra `wfcommons` installs. DispatchAtlas holds the names
  of nine recipes and the smallest request each one accepts, which are
  measurements of this library. It holds no recipe.
- **Place**: <https://github.com/wfcommons/WfCommons> and
  <https://pypi.org/project/wfcommons/>.
- **Version**: the extra asks for version 1.6 or a later 1.6 release. Tag `v1.6` is
  commit `af0a6c723d997c6c7f0801bb150ed6cd99fe366f`.
- **Terms**: the repository holds the GNU Lesser General Public License, version 3,
  and the package index names the same licence.
- **Digest**: the file `uv.lock` of the DispatchAtlas repository pins the digests of
  the release files of version 1.6.

### WfCommons instances

- **Use**: `read_wfcommons` reads an instance that you download, in version 1.4,
  1.5, or 1.6 of the WfFormat schema. The package holds no instance.
- **Place**: <https://github.com/wfcommons/WfInstances> for the instances and
  <https://github.com/wfcommons/WfFormat> for the schema.
- **Version**: the library pins none. The newest tag of the instances is `v1.5`,
  commit `1fd739359dd3ef2d68aa4e5aefaf11df43c617ae`.
- **Terms**: both repositories hold the GNU Lesser General Public License,
  version 3.
- **Digest**: none.

### WorkflowSim files

- **Use**: `fetch_workflowsim` downloads the Pegasus DAX files of the repository,
  `verify_workflowsim` checks a folder of them, and `read_pegasus_dax` reads a
  file. The package holds the names, sizes, and digests in the table below. It holds
  no file.
- **Place**: folder `config/dax` of <https://github.com/WorkflowSim/WorkflowSim-1.0>.
- **Version**: commit `d3ea21afd8ce6479bd292d3bd7469045d7a36089` of 8 November 2021.
- **Terms**: the repository makes several statements that differ. `README.md` names the
  Apache License, version 2.0. `license.txt` holds the text of the GNU Lesser General
  Public License, version 3. `license-workflowsim.txt` holds a notice of the Globus
  Toolkit Public License. `release_notes.txt` names the LGPL for CloudSim. The headers of
  source files under `sources/org/workflowsim` name the Apache License, version 2.0, and
  those under `sources/org/cloudbus` name the GNU General Public License. None of these
  statements speaks of the workflow files in particular, and the files hold no statement
  of their own.
- **Origin**: the files of the five applications give a date from 2008 to 2012 in
  their first lines, and no terms. The Pegasus project publishes a generator of such
  workflows (Bharathi et al. 2008), and its repository
  <https://github.com/pegasus-isi/WorkflowGenerator> states no licence.
- **Digest**: the size and the SHA-256 digest of every file, of the bytes as the
  repository stores them. A git checkout that converts line endings holds other
  bytes.

<!-- dispatchatlas:workflowsim-files -->

`read_pegasus_dax` reads 21 of the 22 files. It refuses `Epigenomics_997.xml`, which
gives negative sizes for 114 of the files that its jobs list. The number in a
name is not always the number of jobs: `Epigenomics_46.xml` has 47, `Sipht_30.xml` 29,
`Sipht_60.xml` 58, `Sipht_100.xml` 97, and `Sipht_1000.xml` 968.

### Alibaba 2018 cluster trace

- **Use**: `iter_alibaba_batch` reads the table `batch_task.csv` that you download.
  The package holds no row of the trace.
- **Place**: folder `cluster-trace-v2018` of <https://github.com/alibaba/clusterdata>.
- **Version**: the library pins none. The last commit to the folder is
  `fbfe2e24eec8713e5707368f5a990cb68225c07a` of 27 February 2023.
- **Terms**: the repository holds no licence file. The `README.md` of the repository
  allows any use for research or study, and asks to be told of publications that use
  the trace.
- **Digest**: the library pins none. The file `trace_2018.md` of the folder gives the
  SHA-256 digest of the archive `batch_task.tar.gz` as
  `7c4b32361bd1ec2083647a8f52a6854a03bc125ca5c202652316c499fbf978c6`.

## Platforms and failures

### Azure machines of two testbeds

- **Use**: `azure_platform` takes the core counts, bandwidths, and latencies of three
  Azure machines from two articles. The speeds per core are a choice of this library.
- **Place**: Tuli et al. (2022), Table 3, and Tuli, Casale and Jennings (2021),
  Section 6.1.
- **Version**: <https://arxiv.org/abs/2104.14392v3>, page 11, and
  <https://arxiv.org/abs/2112.07269v1>, pages 7 and 8.
- **Terms**: the pages of both articles on arXiv link the Creative Commons Attribution
  4.0 licence.
- **Digest**: none.

### Default platform

- **Use**: `three_tier_platform` has default hardware and links for devices and for
  edge, fog, and cloud nodes. The values are orders of magnitude, a choice of this
  library. They come from no source and are no measurement.

### Failure Trace Archive

- **Use**: `FAILURE_TRACE_ARCHIVE` restates the parameters of eight laws that Kondo,
  Javadi, Iosup and Epema (2010) fitted to four traces. The package holds no trace.
- **Place**: Table VI of the article, page 5 of the copy that the archive's own site
  published, which the Internet Archive holds at
  <https://web.archive.org/web/20120515125103/http://fta.inria.fr/apache2-default/pmwiki/pub/fta_paper.pdf>.
- **Version**: the copy captured on 15 May 2012.
- **Terms**: none found beside a line on copyright. The site of the archive gave no page
  on the day of reading. The Internet Archive holds its pages
  [Purpose](https://web.archive.org/web/20121229160052/http://fta.inria.fr/apache2-default/pmwiki/index.php?n=Main.Purpose)
  and
  [Download](https://web.archive.org/web/20121229160305/http://fta.inria.fr/apache2-default/pmwiki/index.php?n=Main.Download)
  as of 29 December 2012, and its home page as of
  [20 March 2020](https://web.archive.org/web/20200320024228/http://fta.scem.westernsydney.edu.au/)
  and
  [17 May 2025](https://web.archive.org/web/20250517005015/http://fta.scem.westernsydney.edu.au/).
  The foot of each page says that the copyright is with the respective owners. The page
  Download asks users to cite the article.
- **Digest**: none.

## Shop and project instances

### OR-Library

- **Use**: the package restates the seeds of Taillard's 120 flow shops, 80 job shops,
  and 60 open shops, and the bounds listed with the open shops. It generates the
  instances from the seeds. `load_instance` and the suites `orlib-job-shop` and
  `orlib-flow-shop` read files that you download. The tests in the source distribution
  hold copies of four instances and of the matrices that check the generator.
- **Place**: the seeds and bounds are those of
  <https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/flowshop2.txt>,
  <https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop2.txt>, and
  <https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/openshop.txt>. The files to
  download are <https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop1.txt>
  and <https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/flowshop1.txt>.
- **Version**: the files carry none.
- **Terms**: the page
  <https://people.brunel.ac.uk/~mastjjb/jeb/orlib/legal.html> says that all material
  is freely available for use and that the MIT licence applies, with a copyright of
  J. E. Beasley of 2010. That licence asks that its notice goes with every copy or
  substantial portion. The file `LICENSES/OR-Library.txt` holds the notice and ships with
  the package and with the source distribution.
- **Digest**: the package holds a digest of the routes of each generated job shop,
  which is a check of the generator and not of a file.

### ScheduleOpt benchmarks

- **Use**: the package holds the 80 job shops of Demirkol, Mehta and Uzsoy as files,
  byte for byte, and the lower and upper bounds of `ta01` to `ta80` and `dmu01` to
  `dmu80`, as the bound list `scheduleopt-2026-11-21`.
- **Place**: <https://github.com/ScheduleOpt/benchmarks>. The instances are those of
  <https://github.com/ScheduleOpt/benchmarks/tree/main/jobshop/instances/text/DemirkolMehtaUzsoy1998>
  and the bounds those of `jobshop/solutions/bks.json`.
- **Version**: commit `af68a647c1d62a342b596d23dcb57011715f3ffd` of
  21 November 2026.
- **Terms**: the file `LICENSE` at that commit is the
  [Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
  licence. The instance files and the bounds stay under it inside the package, and the
  notes beside them link its text, as the licence asks. The code of the package is under
  the MIT licence.
- **Digest**: the file `NOTICE.txt` beside the instances gives the SHA-256 digest of
  each. The digest of `bks.json` is
  `b1f6a9fbc38b428ff23bb71e0f8f06b330eca9c43d4997b60f6d92b322e9cec0`.

### Optimizizer

- **Use**: the package restates the lower and upper bounds of `ta01` to `ta80` and
  `dmu01` to `dmu80`, as the bound list `optimizizer-2026-11-08`.
- **Place**: the pages `TA.php` and `DMU.php` of <https://optimizizer.com/>.
- **Version**: the state that the pages print as "Last update: November 08, 2026", read
  on 24 November 2026. On 24 December 2026 the pages print December 12, 2026.
- **Terms**: none found. The two pages, the home page, and the page `jobshop.php` state
  none.
- **Digest**: the data file of the bound list gives the SHA-256 digests of the two
  pages as they were read.

### Bounds from two articles

- **Use**: the package restates the bounds of `ta01` to `ta50`, which
  `reference_values` reads.
- **Place**: Peng, Lü and Cheng (2015), Table 8, and Gonçalves and Resende (2014),
  Table A7. The data file names the table and the page of every value.
- **Version**: the published articles, <https://doi.org/10.1016/j.cor.2014.08.006> and
  <https://doi.org/10.1111/itor.12044>.
- **Terms**: the Crossref records of the articles link the terms of their publishers,
  <https://www.elsevier.com/tdm/userlicense/1.0/> and
  <http://onlinelibrary.wiley.com/termsAndConditions#vor>. Neither record names an open
  licence. The first address leads to a page on text and data mining, which allows
  subscribers to mine articles for research that is not commercial. The page at the
  second address was not read.
- **Digest**: none.

### Results from three articles

- **Use**: the package restates the makespans that the authors print for their own
  methods, which `published_results` reads: two averages on `ta01` to `ta50` and one
  best makespan on `dmu66` to `dmu80`.
- **Place**: Gonçalves and Resende (2014), Table A7, Peng, Lü and Cheng (2015), Table 8,
  and Zhang et al. (2007), Table 6. The data files name the pages and the columns.
- **Version**: the published articles, <https://doi.org/10.1111/itor.12044>,
  <https://doi.org/10.1016/j.cor.2014.08.006> and
  <https://doi.org/10.1016/j.cor.2005.12.002>.
- **Terms**: those of the [two articles above](#bounds-from-two-articles). The Crossref
  record of the third links <https://www.elsevier.com/tdm/userlicense/1.0/> as well.
- **Digest**: none.

### Flexible job shops

- **Use**: the suite `brandimarte` reads files that you download. The package holds
  none of them.
- **Place**: <https://people.idsia.ch/~monaldo/fjsp.html>.
- **Version**: the page gives none.
- **Terms**: none found on that page.
- **Digest**: none.

### PSPLIB

- **Use**: the suites `psplib-j30`, `psplib-j60`, `psplib-j90`, and `psplib-j120` read
  files that you download. The package holds none of them.
- **Place**: <https://www.om-db.wi.tum.de/psplib/getdata.php?mode=sm>.
- **Version**: the page with the files gives none. The
  [news page](https://www.om-db.wi.tum.de/psplib/latenews.php) names version 2.1 of
  15 March 2005, a new version of 17 June 2015, and an update of the site on 6 May 2026.
- **Terms**: none found. The pages that welcome the reader, describe the library,
  explain the download, offer the data, and give the news state none.
- **Digest**: none.
