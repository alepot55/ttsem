# Changelog

What changed for a user of the package, newest first. The dates are the uploads to PyPI.

## 0.2.3 (1 January 2027)

- **Out of bounds: a tensor that is a view is bounded by the view.** An access that left a slice or a
  padded tensor and stayed in the buffer behind it passed as a good one. A program that reaches past
  a view on purpose (`x.as_strided` beyond `x`) is now a fault.
- Tensors wrapped by a library with the real one in `_base`, as FlagGems' `StridedBuffer` does, can be
  passed to a kernel; the run stopped with a `TypeError`.
- A launch returns an object that can be launched again, as Triton's compiled kernel can. It returned
  None, and a library that keeps the kernel of its first call stopped at the second.

Documentation: a shorter README, with the evidence and the comparison in pages of their own
([docs/EVIDENCE.md](docs/EVIDENCE.md), [docs/COMPARISON.md](docs/COMPARISON.md)), and this file.

## 0.2.2 (24 December 2026)

- **Validator: the exit code says whether every stage was checked.** 0: every stage before the LLVM
  dialect agrees with the reference, on every launch. 1: a stage differs, or a pass makes a defined
  result undefined. 2: neither was found, but a stage was not decided, or the program or a compile
  failed. 0.2.1 could say that every stage agrees when some had not been decided.
- **Validator: each launch is compared with its own stages**, not with those of the first launch, and
  a program that reads a result to choose its next kernel makes the launches the reference made. A
  pass that only adds reads is named.
- **Out of bounds: an index that lands in another argument of the launch is a fault.** Each storage
  now has an address range of its own; before, such an access passed as a good one.
- **Judge: an answer that makes PyTorch import its compiler**, by stepping an optimizer for
  instance, is no longer called `tampered`.

## 0.2.1 (16 November 2026)

- **Judge: the reference and the answer each get their own copy of a trial's inputs.** When a
  reference changed its input in place, a correct answer was `wrong` and a wrong one could be
  `verified`. Verdicts stored by 0.2.0, in an `--out` directory or a reward cache, are read back as
  they were: judge in a new directory.
- `ttsem.reward.openenv_adapter`: the judge as an OpenEnv environment, behind the optional extra
  `openenv`.

## 0.2.0 (15 November 2026)

- `ttsem.reward`: the judge as an RL reward, in gate or score mode, with a verl adapter. A prototype.
- Python 3.10 and 3.11 are supported; 0.1.0 needed 3.12.
- Judge: the random seed is set before a task is imported, so a task that draws values at module
  level gives the reference and the answer the same ones.
- The TTIR of Triton 3.9.0 is read and run. The `triton` extra still pins 3.8.0.

0.1.1 was a version number on `main` in October. It was never released; what it held is in 0.2.0.

## 0.1.0 (16 October 2026)

The first release: the semantics of TTIR and TTGIR, the validator per pass, the minimiser, the race
detectors, `ttsem.sanitize` for scripts and pytest suites, and the judge of KernelBench and
TritonBench answers.
