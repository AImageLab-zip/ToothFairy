<p align="center">
<img src="https://ditto.ing.unimore.it/media/toothfairy-logo.png" style="margin: 0 auto;">
</p>

# ToothFairy Challenges

This repository collects the code of the **ToothFairy** challenge series and of the **ODIN** (Oral and Dental Image aNalysis) challenge cluster, held at MICCAI since 2023 and focused on cone-beam computed tomography (CBCT) and other oral and dental imaging. For each edition you will find:

- **algorithm templates** to build a Grand Challenge submission;
- **evaluation code**, the same used to compute the leaderboards;
- **participants' algorithms**: code released by the teams, with links to their repositories and their final ranks.

## Editions

| Edition | Venue | Task(s) | Code | Challenge | Dataset |
|---|---|---|---|---|---|
| ODIN 2026 | MICCAI 2026 | ToothFairy4: maxillofacial and surgical report generation from CBCT<br>Bite2Text: orthodontic report generation from intraoral scans and photographs | [`ODIN2026/`](ODIN2026) | [odin2026.grand-challenge.org](https://odin2026.grand-challenge.org/) | [ToothFairy4](https://ditto.ing.unimore.it/toothfairy4/), [Bite2Text](https://ditto.ing.unimore.it/bite2text/) |
| ToothFairy3 (ODIN 2025) | MICCAI 2025 | Task 1: fast multi-class segmentation of CBCT volumes<br>Task 2: interactive (click-based) segmentation of the inferior alveolar canal | [`ToothFairy3/`](ToothFairy3) | [toothfairy3.grand-challenge.org](https://toothfairy3.grand-challenge.org/) | [ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/) |
| ToothFairy2 | MICCAI 2024 | Multi-structure segmentation of CBCT volumes (42 classes) | [`ToothFairy2/`](ToothFairy2) | [toothfairy2.grand-challenge.org](https://toothfairy2.grand-challenge.org/) | [ToothFairy2](https://ditto.ing.unimore.it/toothfairy2/) |
| ToothFairy | MICCAI 2023 | Segmentation of the inferior alveolar canal in CBCT volumes | [`ToothFairy/`](ToothFairy) | [toothfairy.grand-challenge.org](https://toothfairy.grand-challenge.org/) | [ToothFairy](https://ditto.ing.unimore.it/toothfairy/) |

Each edition folder has its own README with more details on the tasks, the templates and the evaluation.

## Repository structure

```
ODIN2026/
├── ToothFairy4/                   # Track 1: report generation from CBCT
│   ├── algorithm/                 #   submission template
│   ├── evaluation/                #   evaluation code
│   └── algorithms/                #   participants' code
└── Bite2Text/                     # Track 2: report generation from intraoral scans and photographs
    ├── algorithm/  evaluation/  algorithms/
ToothFairy3/
├── Multi-Instance-Segmentation/   # Task 1: template and evaluation
├── Interactive-Segmentation/      # Task 2: template, click simulation and evaluation
└── algorithms/                    # participants' code and final ranks
ToothFairy2/
├── algorithm/  evaluation/  algorithms/
ToothFairy/
├── algorithm_example/  evaluation/  algorithms/
```

The Docker images of the first edition's submissions are also available on [Docker Hub](https://hub.docker.com/u/toothfairychallenge).

## Editions in brief

**ODIN 2026 (MICCAI 2026).** A cluster of two report-generation tracks, presented at the [ODIN 2026 workshop](https://odin-workshops.org/2026/). ToothFairy4, the fourth edition of the series, asks for maxillofacial and surgical reports from CBCT volumes; Bite2Text asks for orthodontic reports from intraoral scans and intraoral photographs. Organised by the [University of Modena and Reggio Emilia](https://www.unimore.it/) with [Radboud University](https://www.ru.nl/).

**ToothFairy3 (MICCAI 2025).** Run together with 3DTeethSeg2 as ODIN 2025, and presented at the [ODIN 2025 workshop](https://odin-workshops.org/2025/) in Daejeon, Korea. Task 1 extended the segmentation classes with pulp chambers and root canals, incisive canals and the lingual canal, and ranked submissions on both accuracy and inference time. Task 2 introduced interactive, click-based segmentation of the inferior alveolar canal. Organised by the University of Modena and Reggio Emilia with Radboud University and the [Karlsruhe Institute of Technology](https://www.kit.edu/english/).

**ToothFairy2 (MICCAI 2024).** Extended the task from the inferior alveolar canal alone to 42 maxillofacial structures, including jaws, teeth, sinuses, pharynx, crowns, bridges and implants. Organised by the University of Modena and Reggio Emilia with Radboud University.

**ToothFairy (MICCAI 2023).** The first edition: segmentation of the inferior alveolar canal in CBCT volumes, with dense and sparse annotations. Organised by the University of Modena and Reggio Emilia with Radboud University.

## Datasets and citation

The datasets are not stored in this repository. They are distributed through [Ditto](https://ditto.ing.unimore.it/), each under its own licence. If you use a dataset, please cite the papers listed in the **How to cite** section of its Ditto page (see the *Dataset* column above).

## Contact

For questions about a challenge, please use the forum of the corresponding Grand Challenge website. For problems with the code in this repository, please open an [issue](https://github.com/AImageLab-zip/ToothFairy/issues).

## License

The code in this repository is released under the [PolyForm Noncommercial License 1.0.0](LICENSE): it can be used, modified and shared for research and other non-commercial purposes, but not for commercial use. Folders that contain their own `LICENSE` file (for example, some participants' algorithms) are distributed under that licence. The datasets are distributed separately under their own licences (see the Ditto pages).
