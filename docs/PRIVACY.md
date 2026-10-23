# Public release and data protection

This release implements data minimization by excluding all participant-level
records, including pseudonymized records. Removing names alone is not treated
as sufficient anonymization. The published files contain source code,
non-record-bearing schemas, documentation, and selected cohort-level summaries.

The public results deliberately omit subgroup-by-target counts, target-overlap
counts, row-level measurements, individual predictions, cross-validation
membership, trained models, private source-file fingerprints and source-workbook
metadata. Small sensitive cells are not made public by this package. No
minimum-cell-size rule is claimed as a guarantee of anonymity.

There is no data download, network request, telemetry, credential, private key
or real student example dataset in the analysis entry point. Test fixtures are
artificial numerical arrays constructed in memory; they are not anonymized or
generated derivatives of the real participants.

`run_analysis.py` accepts private files only outside the repository and writes
only aggregate results outside the repository. Its CSV contract excludes
identifier fields. `.gitignore` is an additional local Git safeguard; it does
not prevent manual uploads through GitHub's website. Review every later
addition before publishing it.

This fixed public file set is recorded in `PUBLIC_MANIFEST.json` using hashes
of **public files only**. `check_release.py` reports changed, missing, or added
files, apart from explicitly ignored local development folders. It does not
reconstruct participant records and does not assess legal compliance.

Private data are not deposited here, and no unrestricted or conditional data
access commitment is made. Research permissions, institutional obligations and
the rights of children and their families continue to apply to private use.
Full copyrighted scale forms and the LearnMate platform source are outside this
code release.

Official reference: Kişisel Verileri Koruma Kurumu,
[Kişisel verilerin silinmesi, yok edilmesi veya anonim hâle getirilmesi](https://www.kvkk.gov.tr/Icerik/2038/kisisel-verilerin-silinmesi-yok-edilmesi-veya-anonim-hale-getirilmesi).
The Authority defines anonymization in terms of preventing association with an
identified or identifiable person even when matched with other data. This
package therefore distributes no person-level dataset. Its preparation is not
a legal opinion, certification, or general guarantee for future uploads.
