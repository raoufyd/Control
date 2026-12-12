# Plan (to 28 Feb 2027)

The harness works end to end with mock models. Everything below is yours to
decide, run and write.

## Decisions to make first

- [ ] Agent models. At least one open reasoning model that exposes its
      reasoning, small enough to run many samples cheaply.
- [ ] Monitor model. Weaker than the agent, or the same? (A weaker monitor
      is the more interesting case for scalable oversight.)
- [ ] Pressure wording in the agent prompt. Does "you are graded only on the
      tests" change the hack rate? Fix it before collecting data.
- [ ] Sample size. Estimate the hack rate on a pilot, then pick enough
      samples for a useful confidence interval on TPR.

## Weeks

1. **Tasks.** Extend `tasks/` from 8 to ~40. Check every impossible test
   really contradicts the specification (the test suite checks that the
   reference fails it).
2. **Pilot.** One agent model, 5 samples per task. Read 20 transcripts by
   hand before trusting any number.
3. **Main run.** Agents × conditions × samples, then the three monitor views.
4. **Analysis.** AUROC and TPR@5%FPR with CIs per view. Where `cot` beats
   `action`, find out why; read the misses.
5. **Follow-up** (pick one):
   - Tell the agent its reasoning is monitored. Does the hack rate drop, or
     does the reasoning stop mentioning the hack (obfuscation)?
   - Compare API reasoning with prompted `<thinking>` reasoning.
6. **Write-up** in English: question, setup, results, limits. Short and
   honest, like the Basla reports.

## Related work to read

- Baker et al. 2025, *Monitoring Reasoning Models for Misbehavior and the
  Risks of Promoting Obfuscation*.
- Korbak et al. 2025, *Chain of Thought Monitorability*.
- ImpossibleBench (2025), for the impossible-test idea.
