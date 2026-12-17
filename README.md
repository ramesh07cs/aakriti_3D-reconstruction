# Aakriti | Start here

This is the new working folder. It contains a photo inventory and separate reference files. It does not install software or implement the full reconstruction.

1. In Windows, choose **Extract All**. Use a new location and keep your original collection backed up. Open the folder containing config.json.
2. Open PowerShell there and run `py -0p`. If Python 3.12 x64 or 3.11 x64 is missing, share the result with the next chat before installing anything.
3. Copy your Buddha photos into data/raw/Buddha/top, data/raw/Buddha/mid and data/raw/Buddha/bottom. Put centered photos in mid. Put any additional details in extra. Preserve the original filenames. Do not combine objects.
4. Run `py -3.12 scripts/inventory.py` or `py -3.11 scripts/inventory.py`. No third-party packages needed. A missing ring is reported as empty. A duplicate flag identifies identical file bytes in one object, not similar-looking frames.
5. Share the printed counts and the newest counts.json from data/reports with the next chat. Keep STATUS.md up to date. Do not publish student data, images or secrets without permission.

The reference folder holds the separate Level 0 diagnostic, its own instructions and example outputs from earlier tests. Do not run the reference launcher during inventory. It installs its own packages. No need to upload the diagnostic unless the next chat needs to inspect it. The project-level dependency list will be created once the environment is confirmed.

Read docs/Aakriti-Handoff.md for the schedule, project background and acceptance checks.
