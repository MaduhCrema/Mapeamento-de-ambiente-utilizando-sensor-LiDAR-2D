# 2D LiDAR Mapping

A Python-based project for acquiring, processing and combining 2D LiDAR point clouds to represent indoor environments.

The project explores sensor data acquisition, client-server communication, coordinate transformations and landmark-based point cloud analysis.

## Overview

This project uses a 2D LiDAR sensor connected to a Raspberry Pi to collect distance measurements and generate point clouds representing indoor environments.

The acquisition process runs on the Raspberry Pi, while a client receives the collected data and stores it for further processing and visualization.

The processing stage explores landmark extraction, point cloud alignment and the combination of multiple scans to build a more complete representation of an environment.

## Features

- **LiDAR data acquisition:** reads measurement packets through a serial connection.
- **Coordinate conversion:** transforms polar measurements into Cartesian coordinates.
- **Client-server communication:** transfers measurement batches using TCP sockets and JSON.
- **Data storage:** exports measurements and coordinates to CSV files.
- **Landmark extraction:** identifies representative points using clustering techniques.
- **Point cloud alignment:** applies translation and rotation to compensate for sensor displacement.
- **Point cloud combination:** matches nearby points and combines multiple scans.
- **Visualization and analysis:** evaluates landmark persistence, wall continuity and scan consistency.

## Architecture

The project is organized into two main stages:

### 1. Data acquisition

The acquisition process runs on the Raspberry Pi connected to the LiDAR sensor.

`read_data.py` reads the serial data, decodes measurement packets and calculates the Cartesian coordinates of the detected points.

The measurements are grouped and transmitted to the client through a TCP connection using JSON.

### 2. Data collection and processing

`collect_data.py` receives the transmitted measurements and stores them in CSV files.

The collected data can then be processed using `landmarks.py`, which provides functions for:

- Extracting landmarks using DBSCAN.
- Finding correspondences between landmarks.
- Applying coordinate transformations.
- Combining point clouds.
- Evaluating landmark persistence and wall continuity.
- Visualizing the resulting point clouds.

`CalcLidarData.py` contains the packet decoding and measurement conversion logic.

## Technologies

- Python
- Raspberry Pi
- 2D LiDAR
- Serial communication
- TCP sockets
- JSON and CSV
- NumPy
- Matplotlib
- Scikit-learn
- psutil

## Project structure

```text
.
├── read_data.py          # LiDAR acquisition and TCP server
├── collect_data.py       # TCP client and CSV data storage
├── CalcLidarData.py      # LiDAR packet decoding
├── landmarks.py          # Landmark extraction and point cloud processing
└── README.md
```

## Requirements

The project uses Python 3 and the following packages:

```bash
pip install pyserial numpy matplotlib scikit-learn psutil
```

A compatible 2D LiDAR sensor and a Raspberry Pi with serial access are required for real data acquisition.

## Running the project

### 1. Start the acquisition server

Connect the LiDAR sensor to the Raspberry Pi and check the serial device configured in `read_data.py`.

```bash
python read_data.py
```

### 2. Start the data collection client

Configure the client address and port in `collect_data.py` to match the server's reachable network address.

```bash
python collect_data.py
```

The client stores the received measurements in CSV files containing:

- Angle
- Distance
- X coordinate
- Y coordinate

### 3. Process the collected scans

After collecting the point clouds, configure the input CSV paths and sensor displacement parameters in `landmarks.py`.

```bash
python landmarks.py
```

The processing functions can then be used to extract landmarks, transform scans, compare measurements and visualize combined point clouds.

## Current limitations

This repository represents an experimental implementation of 2D LiDAR mapping.

- Scan alignment currently relies on manually supplied displacement and rotation parameters.
- Landmark matching and point cloud combination are experimental.
- Acquisition and processing are implemented as separate stages.
- Network addresses, serial device paths and input data paths require configuration before execution.

The current implementation should not be considered a complete autonomous SLAM system.

## Motivation

This project was developed as part of an exploration of mobile robotics, embedded systems and indoor environment mapping.

It investigates how LiDAR measurements can be collected and processed under the hardware and computational constraints of a small embedded platform.

![alt text](https://github.com/MaduhCrema/Mapeamento-um-ambiente-utilizando-sensor-LiDAR-2D/blob/master/WhatsApp%20Image%202025-06-09%20at%2010.16.16.jpeg)

