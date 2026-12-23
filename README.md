# From drone photos of a quarry to a planetary driving test

31 public drone photos of the Wietrznia quarry (Kielce, Poland) become a 3D terrain model. Plants are removed, and rocks and craters are added in the numbers known from Mars and the Moon. The result is a test site for rover software, exported as a Gazebo world.

![A drive in Gazebo](figures/gazebo.gif)

![Pipeline](figures/pipeline.png)

## Reconstruction

| | |
|---|---:|
| images registered | 31 of 31 |
| mean reprojection error | 0.61 px |
| height spread between image pairs, median | 11 cm |
| correlation of rendered views with 3 photos kept out of the surface | 0.94, 0.96, 0.93 |

![Views](figures/views.png)

A flight around the reconstructed site, then the same site without plants, with rocks and craters and in lunar light:

![Flight around the site](figures/flyover.gif)

## Driving test in the loop

A stereo camera, an elevation map and a shortest-path planner drive 24 routes per setting. On the bare site every version works. With rocks on 10 % of the ground, a wider safety margin made the software collide more often, 17 times in 24 drives. The planner charged the same price for a rock and for the margin around it, so when the margins closed every gap it drove straight over the rocks. After the fix it collided once.

![One drive of the test software](figures/drive.gif)

![Driving test](figures/sil.png)

## Driving in Gazebo

The routes that the fixed software drove in my own simulator were driven again in Gazebo Sim 8 by a four-wheeled rover with rigid-body physics and lunar gravity. Of the first 12 routes 4 left the site over its edge. The planner had used the strip along the border, where my simulator quietly continues the ground and Gazebo does not. With a border of 1.2 m that the planner must not enter, 13 of 13 routes of 44 to 112 m reach the goal, typically 6 cm away from the planned line.

![Routes in Gazebo](figures/gazebo.png)

Details in [`report/report.pdf`](report/report.pdf).

## Run it

The reconstructed site ships with the repository, so the driving test runs without the photos:

```bash
pip install -r requirements.txt      # a C compiler is needed for the ray caster
cd src
python run.py       # Gazebo export and 600 drives; about 45 min on two cores
python figures.py
python animate.py   # flyover.gif and drive.gif; needs ffmpeg
```

To rebuild the site from the photos (2.2 GB):

```bash
git clone https://github.com/merkato/odm_wietrznia ../data/wietrznia
python reconstruct.py ../data/wietrznia/images /tmp/wietrznia   # about 8 min
python run.py /tmp/wietrznia/dsm.npz
```

To look at the world in Gazebo Sim: `cd gazebo && gz sim wietrznia.sdf`. To drive in it (Gazebo Sim 8 with its Python bindings, for example from conda-forge):

```bash
python gazebo_routes.py                                  # plans the routes
python gazebo_drive.py ../results/gazebo_routes.json ../results/gazebo_drives.json
python gazebo_drive.py ../results/gazebo_routes.json /tmp/one.json /tmp/frames 9   # films route 9
python gazebo_film.py ../figures /tmp/frames /tmp/one.json
```

| file | purpose |
|---|---|
| `src/reconstruct.py` | structure from motion (COLMAP), stereo, georeferenced surface |
| `src/environment.py` | plant removal, rocks, craters, texture, Gazebo export |
| `src/sil.py` | simulated camera, mapping, planning and driving |
| `src/gazebo_routes.py`, `src/gazebo_drive.py` | routes and rover for Gazebo, path following, logs and camera frames |
| `data/site.npz` | reconstructed 64 m x 64 m site at 8 cm |

## Credits and limits

Photos: Tomasz Nycz, [odm_wietrznia](https://github.com/merkato/odm_wietrznia), MIT licence. The large shapes stay terrestrial, rocks are placed at random, and the simulated rover knows its position exactly. In Gazebo the ground is rigid, so sinkage and slip in soil are missing.
