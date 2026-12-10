# 3D reconstruction with SIFT (photogrammetry)

Team project for **Computer Vision (Visión Artificial)**, UPIITA-IPN, group 3BM14, report dated
3 July 2025. Team: Braulio Farrera Rodríguez, Isaac Fiesco Padilla, Juan Carlos Lerdo Crisóstomo.

There is **no source code** for this project: the reconstruction was done with existing tools
through their graphical interfaces. This file records the workflow from the report so it can be
repeated.

## Workflow (from the report)

1. **Capture.** 51 photos of the object (a LEGO BrickHeadz figure) from different angles with a
   phone, 4,032 × 3,024 px. Light: the phone's flashlight, diffused to avoid strong reflections.
2. **COLMAP.** New project/database with the 51 images → feature extraction (COLMAP's
   extractor is SIFT) → feature matching between the images → reconstruction, which produced a
   point cloud of **235,101 points**.
3. **MeshLab.** The geometry that belonged to the background and the base (floating "islands")
   was selected and deleted, then a **Laplacian Smooth** filter reduced bumps and small holes.
4. **Cura.** The cleaned mesh was exported as STL, sliced in Cura and the G-code sent to a 3D printer.

## Tools

COLMAP, MeshLab, Ultimaker Cura, a phone camera and an FDM 3D printer.

## Not available

- The 51 photos (`IMG_7692.JPG` … in the report) are not in the course folder or elsewhere on
  the drive that was searched, so the reconstruction could not be reproduced here.
- No COLMAP project, point cloud (`.ply`) or mesh file was found either; the figures on the
  portfolio page are taken from the report.
