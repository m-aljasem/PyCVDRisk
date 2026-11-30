# globorisk at commit ea83370 (the developers' repository)

- Repository: https://github.com/boyercb/globorisk (the developers' R package; vendored release at `../globorisk`)
- Commit: ea833709d3b7e7f691f666054677d0094f3b10e7 (2026-10-14, "Merge pull request #2 ... typo in risk equation for
  globorisk-lac"; the fix is commit 887f1c4, closing issue #1, opened by the maintainer the same day)
- Version in DESCRIPTION: 1.0.2, unchanged from the release (commit af8322e)
- Licence: MIT + file LICENSE (LICENSE, LICENSE.md and DESCRIPTION here, identical to the release's)
- Files: `R/globorisk.R` only, sha256 2797ec2edc24bd74d651f0c5adeb136b58a72860fb5fd12e0a71fa117e448d3f
  (git blob 917734301273aeda07cb9aeaad24af42ae77dc17). It differs from the release in line 259 only:
  `sex * smk_c * main_sbpsexc` became `sex * sbp_c * main_sbpsexc`. `R/sysdata.rda` is the same blob as the
  release's (a8ebce168b396049382608efa5e0c2979fec6c36), so `../globorisk/R/sysdata.rda` is used.
