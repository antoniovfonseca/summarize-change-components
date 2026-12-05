<img src="https://raw.githubusercontent.com/antoniovfonseca/summarize-change-components/refs/heads/main/logos/app_cover.png" width="1000" height="180"> 

# **Summarize Components of Change in a Cross-Tab Matrix**
[![DOI](https://img.shields.io/badge/DOI-10.1111%2Ftgis.70136-green)](https://doi.org/10.1111/tgis.70136)
[![AI Assisted](https://img.shields.io/badge/AI%20Assisted-Code%20Generation-success)](#AIdisclosure)
---
This repository contains the implementation and data associated with the research published in **Transactions in GIS**.

**Authors:** [Antonio Fonseca](https://orcid.org/my-orcid?orcid=0000-0001-6309-6204), [Robert Gilmore Pontius Jr](https://wordpress.clarku.edu/rpontius/)

**Institution:** [Clark University](https://www.clarku.edu/)

**What is QUEST:**

QUEST, which stands for Quantity, Exchange, Shift, and Trajectories, is a framework that summarizes how the classes of a time series of categorical maps change. QUEST computes four analyses:

1. **Class size:** the number of locations of each class at each time point.
2. **Number of changes:** the number of times each location changes class during the time series, summarized for each time interval, for the whole time series and as a map.
3. **Trajectories:** the classification of each location into one of five patterns of change during the time series: stable, stable with alternation, direct extent change, extent change with alternation, and extent change with no direct transition.
4. **Change components:** the decomposition of change into five components, Quantity, Allocation Exchange, Allocation Shift, Alternation Exchange and Alternation Shift, for the whole time series, during each time interval and for each class.

**Data of the Transactions in GIS article:**

The [Transactions in GIS article](https://doi.org/10.1111/tgis.70136) illustrates the concepts with land cover maps of western Bahia, Brazil:
- **Source:** [MapBiomas Project](https://brasil.mapbiomas.org/en/)
- **Coverage:** Western Bahia, Brazil, 5-year time intervals from 1990 to 2020.
- **Resolution and Format:** TIF files at 30m resolution.

🌍 **Launch the interactive dashboard here (we recommend using Google Chrome browser):**  
👉 [https://huggingface.co/spaces/antoniovicgf/change-components-dashboard](https://huggingface.co/spaces/antoniovicgf/change-components-dashboard)

**Dataset:**

The dataset of the article is available in the Zenodo repository. You can access it [here](https://doi.org/10.5281/zenodo.15106894).

---
## Notebooks

The notebooks in `notebooks/v3` implement QUEST:

1. `01_agentic_ai_quest_metrics.ipynb`: the QUEST agent, which answers questions in natural language about a time series of maps by calling deterministic QUEST tools through the Gemini API. Runs in Google Colab or on your computer. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/antoniovfonseca/summarize-change-components/blob/main/notebooks/v3/01_agentic_ai_quest_metrics.ipynb)
2. `02_quest_gee_cloud_processing.ipynb`: exports the GLanCE global land cover maps from Google Earth Engine by continent and applies QUEST to them. Runs in Google Colab. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/antoniovfonseca/summarize-change-components/blob/main/notebooks/v3/02_quest_gee_cloud_processing.ipynb)
3. `03_quest.ipynb`: QUEST on a time series of classified raster maps. Runs in Google Colab or on your computer. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/antoniovfonseca/summarize-change-components/blob/main/notebooks/v3/03_quest.ipynb)

---
## Quickstart: Run Locally on Your Computer

This environment runs the QUEST notebooks. The QUEST agent uses its own environment, described in [Run the QUEST agent](#run-the-quest-agent).

1. **Clone the repository**  
   ```bash
   git clone https://github.com/antoniovfonseca/summarize-change-components.git
   cd summarize-change-components
   ```
2. **Create and activate a virtual environment**
   ```bash
   conda env create -f environment.yml
   # or, with mamba:
   # mamba env create -f environment.yml
   ```
3. **Activate environment**
   ```bash
   conda activate quest_env
   ```
4. **Launch JupyterLab**
   ```bash
   jupyter lab
   ```

---
## Run the QUEST agent

The agent needs a Gemini API key, which you can create in [Google AI Studio](https://aistudio.google.com/apikey), and one GeoTIFF per time point, all on the same grid. The file names follow a prefix, the year and a suffix, such as `vcr_1990.tif`. The file `notebooks/v3/requirements_agent.txt` lists the versions of the packages that the notebook imports, which cell 1.1 installs in Colab. The file `notebooks/v3/requirements_agent_lock.txt` lists the full environment used to test the agent, with every dependency, for running on your computer.

### In Google Colab

1. Open the agent notebook with the Colab button in [Notebooks](#notebooks).
2. Add your key as a secret named `GEMINI_API_KEY`, with the key icon in the left panel.
3. Run cell 1.1, which installs the package versions of `requirements_agent.txt`.
4. Fill in cell 2.1 and run cell 2.3 to upload the rasters.
5. Run the remaining cells in order and ask questions in Section 5.

### On your computer

1. Clone the repository and enter its folder:
   ```bash
   git clone https://github.com/antoniovfonseca/summarize-change-components.git
   cd summarize-change-components
   ```
2. Create an environment with Python 3.13 and install the packages:
   ```bash
   conda create -n quest_agent python=3.13
   conda activate quest_agent
   pip install -r notebooks/v3/requirements_agent_lock.txt
   pip install ipykernel
   ```
3. Create the file `notebooks/v3/.env` with your key:
   ```bash
   echo "GEMINI_API_KEY=your_key" > notebooks/v3/.env
   ```
4. Copy the rasters to a folder inside `data/`, such as `data/VCR/`. Git ignores the folders `data/` and `outputs/`.
5. Open the agent notebook in VS Code or JupyterLab with the `quest_agent` kernel.
6. In cell 2.1, set the input folder to `data/VCR`. The results go to `outputs/` unless you set another folder.
7. Run the cells in order and ask questions in Section 5.

---
## Citation

If you use this code or methodology in your research, please cite:

> Pontius Jr, R. G., & Fonseca, A. V. (2024). A GIS Method to Summarize Changes Among Classes During a Time Series With an Application to Land Cover in Western Bahia, Brazil. Transactions in GIS. https://doi.org/10.1111/tgis.70136

**BibTeX:**
```bibtex
@article{pontius2024gis,
  title={A GIS Method to Summarize Changes Among Classes During a Time Series With an Application to Land Cover in Western Bahia, Brazil},
  author={Pontius Jr, Robert Gilmore and Fonseca, Antônio V.},
  journal={Transactions in GIS},
  year={2024},
  doi={10.1111/tgis.70136},
  url={https://onlinelibrary.wiley.com/doi/full/10.1111/tgis.70136}
}
```

---
**Acknowledgements:**

The United States National Aeronautical and Space Administration supported this work through the Land-Cover and Land-Use Change Mission Directorate via the grant 80NSSC23K0508 entitled ["Irrigation as climate-change adaptation in the Cerrado biome of Brazil evaluated with new quantitative methods, socio-economic analysis, and scenario models."](https://lcluc.umd.edu/projects/irrigation-climate-change-adaptation-cerrado-biome-brazil-evaluated-new-quantitative)


<img src="https://raw.githubusercontent.com/antoniovfonseca/summarize-change-components/refs/heads/main/logos/nasa_lulc_dark.png" width="150" height="100"> <img src="https://raw.githubusercontent.com/antoniovfonseca/summarize-change-components/refs/heads/main/logos/mapbiomas_geral.png" width="120" height="70">
          <img src="https://raw.githubusercontent.com/antoniovfonseca/summarize-change-components/refs/heads/main/logos/clark_logo_horizontal.png" width="150" height="70">

---
<a id="AIdisclosure"></a>
## AI Use Disclosure
During the preparation of this work, the author used AI tools in order to generate helper functions and debug visualization scripts. After using these tools, the author reviewed and edited the content as needed and takes full responsibility for the content of the publication.
