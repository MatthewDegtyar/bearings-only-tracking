# Limitations

Removed from `report/kf2-report.pdf` on 2026-08-01 and kept here. Every item below
is a real constraint on the reported results, and each is stated against the version
of the sweep that produced the memo (degree-5 cubature rule, 400 runs, survivors).

1. **Track loss is not addressed, and is the more consequential failure.** At the
   widest setting the EKF lost 7 per cent of tracks, the cubature filter 5 per cent,
   and the diagnostic filter supplied with the true position 6 per cent. Correct
   linearisation is therefore of little benefit against track loss, which indicates
   a separate mechanism.

2. **The correction is partial.** It leaves between 9 and 11 per cent of
   overconfidence against a floor of 2 to 4 per cent. That floor is not zero and
   remains unexplained.

3. **The fourth-power relation was examined in sigma only.** Range was not varied,
   and a review identified an additional dependence on sensor noise which the stated
   form omits.

4. **Survivor conditioning makes the headline figures optimistic.** Averaging over
   surviving tracks removes the worst cases preferentially, so the expected value for
   that population lies slightly below 4. The 89 per cent figure becomes 84 per cent
   at a conditional value of 3.8.

5. **Faults were introduced individually.** No combination of wide initial
   uncertainty, aggressive measurement rejection and an incorrect noise model was
   examined, although that combination is what an operational system encounters.

6. **The study is confined to simulation, one geometry and one sensor type.**

## Note on removal

These items are not defects in the work; they are the boundary of what it
establishes. Item 4 in particular bears on the headline number, and Section 8 of the
memo ("Conclusions and recommended work") still refers to correcting the survivor
conditioning, so the two documents should be read together.
