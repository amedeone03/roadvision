# Frozen dataset limitations

These limits are part of `evaluation/freeze/independent_dataset_freeze.json`. The split assignments stay as frozen. They were not moved to make the groups more balanced.

`rv-seq-01` and `rv-seq-05` are different recording sessions that share the commaai road-camera platform and the California highway 280 corridor.

`rv-seq-02` is a Theora re-encode of an earlier mp4. The burned-in clock, the Commons date, and the daylight scene do not agree.

`rv-seq-04` has sparse traffic and an unmarked road. Ego-lane membership will often be `UNDETERMINABLE`.

`rv-seq-03` shows snow on the road shoulders. It is not a rain recording.

`rv-seq-01` uses the comma2k19 nominal 20 Hz rate. The elementary stream has no timestamps, and a 25 fps reading of that file is the raw-HEVC fallback rather than the camera clock.

Some source recordings show identifiable vehicles or people. The recordings, extracted frames, and annotation exports stay out of Git.

`rv-seq-03` is CC BY-SA 4.0, own work by Sillerkiil. `rv-seq-04` is CC BY-SA 4.0, own work by Quahadi. A redistributed derivative needs attribution and share-alike. `rv-seq-02` is CC0, own work by Fernost. `rv-seq-06` is CC0, own work by Choi Kwang-mo. The comma2k19 files stay under that dataset's MIT statement only to the extent the statement covers the video bytes.

These six recordings are the retained evaluation set for this benchmark. They are specific drives, not a sample of every driving condition.

`rv-seq-05` was prepared from `video_ts.mp4`, the same HEVC bitstream with container timestamps. The catalog checksum is the elementary `.hevc` file. The freeze record stores both checksums. The extracted frames were not regenerated.
