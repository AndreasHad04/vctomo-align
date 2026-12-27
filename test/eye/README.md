# 30 random places, checked one by one

The places were picked at random on the 103 published segments, more of them where a scroll has more segments. The seed and the rule are in `lot.json`, written before the draw. No place was drawn again and none was left out for how it looks.

`sheet_1.jpg` to `sheet_3.jpg` show ten places each. Left a raw slice of the old volume with the published segment in yellow. Right the slice of the new volume at the place where HARMOS puts it, in yellow the moved segment and dashed in blue the segment that was not moved. 172 x 172 voxels, four pixels a voxel, nothing smoothed.

The question at each place: does the yellow line on the right lie on the same strand of papyrus as on the left, beside the same grains and gaps? My answers are in `marks_eye.tsv`. 26 times yes, never no, and 4 places cannot be judged (2, 23 and 29 are masked out in both volumes, 3 lies on the wall of the sample holder). At 7 of the 26 (20, 21, 24 to 28) the line that was not moved runs through air or through another sheet.

`places.csv` has the coordinates in both volumes, so every place can be opened in VC3D.

What a check like this shows is whether a line lies on the right strand. It cannot tell a tenth of a voxel from three tenths, the numbers in `../points.csv` are for that.
