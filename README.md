# From drone photos of a quarry to a planetary driving test

31 public drone photos of the Wietrznia quarry (Kielce, Poland) become a 3D terrain model. Plants are removed, and rocks and craters are added in the numbers known from Mars and the Moon. The result is a test site for rover software, exported as a Gazebo world.

![Pipeline](figures/pipeline.png)

## Reconstruction

| | |
|---|---:|
| images registered | 31 of 31 |
| mean reprojection error | 0.61 px |
| height spread between image pairs, median | 11 cm |
| correlation of rendered views with 3 photos kept out of the surface | 0.94, 0.96, 0.93 |

![Views](figures/views.png)

## Driving test in the loop

A stereo camera, an elevation map and a shortest-path planner drive 24 routes per setting. On the bare site every version works. With rocks on 10 % of the ground, a wider safety margin made the software collide more often, 17 times in 24 drives. The planner charged the same price for a rock and for the margin around it, so when the margins closed every gap it drove straight over the rocks. After the fix it collided once.

![Driving test](figures/sil.png)

Details in [`report/report.pdf`](report/report.pdf).

## Run it

The reconstructed site ships with the repository, so the driving test runs without the photos:

```bash
pip install -r requirements.txt      # a C compiler is needed for the ray caster
cd src
python run.py       # Gazebo export and 600 drives; about 45 min on two cores
python figures.py
```

To rebuild the site from the photos (2.2 GB):

```bash
git clone https://github.com/merkato/odm_wietrznia ../data/wietrznia
python reconstruct.py ../data/wietrznia/images /tmp/wietrznia   # about 8 min
python run.py /tmp/wietrznia/dsm.npz
```

To open the world in Gazebo Sim: `cd gazebo && gz sim wietrznia.sdf`. I have checked the file format and the heights, but have not driven in it yet; the test above uses the simulator in `src/sil.py`.

| file | purpose |
|---|---|
| `src/reconstruct.py` | structure from motion (COLMAP), stereo, georeferenced surface |
| `src/environment.py` | plant removal, rocks, craters, texture, Gazebo export |
| `src/sil.py` | simulated camera, mapping, planning and driving |
| `data/site.npz` | reconstructed 64 m x 64 m site at 8 cm |

## Credits and limits

Photos: Tomasz Nycz, [odm_wietrznia](https://github.com/merkato/odm_wietrznia), MIT licence. The large shapes stay terrestrial, rocks are placed at random, and the simulated rover knows its position exactly.

The topic is one of the open challenges listed in the SPRING Lab lecture of the course Space Robotic Systems, Sapienza University of Rome.
