# Clean-room statement (Hartigan–Wong)

Before 2026-12-10, unreleased development versions of `hartigan` contained a
translation of R's GPL-licensed `kmns.f`; it was removed, and the published
repository, which starts from a fresh snapshot, does not contain it.

**Process.** A spec writer read R's `kmns.f`, the StatLib AS 136 program,
Burkardt's ASA136 and that translation, and wrote
`specs/HARTIGAN_WONG_SPEC.md`, a behavioural specification in mathematics
and prose, together with fixtures recorded by running R and builds of the
published program as black boxes. Separate implementers wrote the
Hartigan–Wong code (the `hartigan-wong` package; `hartigan`'s `_hwext.pyx`
engine and the pure-Python reference model `hartigan.reference.hartigan_wong`)
from the specification, the fixture documentation, R's user documentation,
black-box runs and the shared test kit, without reading those sources. They
logged what they read, and their questions were answered by new versions of
the specification.

**Audit.** Independent auditors checked the history, the logs and the
session records, and compared the code with the sources by reading and by
token and structure similarity against unrelated-code controls (the audit
reports are not part of this repository). A re-audit of the release code
(2026-12-20) found no copied or translated code. Similarity is at control
level; the shared fragments are formulas, step order and visit-counting
rules that the specification fixes because bit-identical results require
them.

**Caveats.**
* The first version of the specification (2026-12-10 to 12-12) described
  the cluster bookkeeping in the original program's internal encoding. It
  was corrected in the next version. The reference model written from it
  was replaced before release by a new implementation, written from the
  current specification by a fresh implementer working in a sealed copy of
  the public tree; an internal test oracle written from it is not
  distributed.
* Until 2026-12-12 the fixture documentation used identifiers from the
  sources, and the oracle wrapper showed the original routine's argument
  names; two implementers read them.
* During a later revision of the package, the `hartigan-wong` implementer
  read an audit's prose summary of the original program's structure; the
  changes made afterwards do not touch the bookkeeping or the decision
  rules.
* While the GPL translation was being removed, a search printed about 16
  of its lines to the implementer doing the removal; that implementer's
  algorithm code has since been replaced, and their remaining code in the
  release is configuration, interface and test code.

Correctness is established by tests, including bit-exact comparison with
R's `kmeans`, not by provenance.
