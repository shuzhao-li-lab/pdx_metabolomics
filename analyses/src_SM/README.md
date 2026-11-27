
## Run
**06 -> 07 -> 08 -> 09 -> 10.** Notebook 05 is NOT rerun: the asari projects of `outputs/ms2_lcmsms/<tag>/` are used as they are (the run folder keeps its name). 06 writes to a new `annotation_<timestamp>` folder; 07-10 use the newest.
* 07 chooses the ComBat correction whose annotation (notebook 04) was written last, prints the candidates and stops if the tables of the run do not belong together (`COMBAT_TAG` to choose another).
* The head-to-head (07 step 8b) and the positive controls (10) test the annotation on the authentic standards; the numbers go into figure 2 of notebook 11.
