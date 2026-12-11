# 2D LiDAR Mapping

A Python-based project for acquiring, processing and combining 2D LiDAR point clouds to represent indoor environments.

Developed using a Raspberry Pi 3B and an LD06 2D LiDAR sensor, the project explores embedded data acquisition, client-server communication, coordinate transformations and landmark-based point cloud analysis.

## Overview

The project investigates how a small embedded platform can collect and process LiDAR measurements to generate two-dimensional representations of indoor environments.

The acquisition stage runs on a Raspberry Pi 3B connected to the LD06 sensor. Measurement packets are decoded, converted from polar to Cartesian coordinates and transmitted to a client for storage and further analysis.

The processing stage explores landmark extraction, point cloud alignment and the combination of multiple scans to build a more complete representation of an environment.

## Features

- **LiDAR data acquisition:** reads measurement packets from the LD06 through a serial connection.
- **Packet decoding:** extracts distance, angle, speed, confidence and timestamp information.
- **Coordinate conversion:** transforms polar measurements into Cartesian coordinates.
- **Client-server communication:** transfers measurement batches using TCP sockets and JSON.
- **Data storage:** exports measurements and coordinates to CSV files.
- **Landmark extraction:** identifies representative points using DBSCAN clustering.
- **Point cloud processing:** applies coordinate transformations and compares multiple scans.
- **Scan combination:** explores landmark matching and the combination of nearby points.
- **Performance monitoring:** records processing time, CPU usage and memory information.

## Architecture

The project is organized into two main stages.

### 1. Data acquisition — Raspberry Pi 3B

The Raspberry Pi communicates with the LD06 sensor through a serial connection.

`read_data.py` reads the incoming data, identifies measurement packets and uses `CalcLidarData.py` to decode the sensor information.

The measurements are converted into Cartesian coordinates and grouped into batches before being transmitted to the client through a TCP connection using JSON.

### 2. Data collection and processing

`collect_data.py` receives the transmitted measurements and stores them in CSV files.

The collected data can then be processed using `landmarks.py`, which includes functions for:

- Extracting landmarks using DBSCAN.
- Finding correspondences between landmarks.
- Applying translation and rotation transformations.
- Combining point clouds.
- Evaluating landmark persistence and wall continuity.
- Visualizing the resulting point clouds.

This separation makes it possible to collect measurements on the embedded platform and perform more computationally intensive analysis separately.

## Technologies

- Python
- Raspberry Pi 3B
- LD06 2D LiDAR
- Serial communication
- TCP sockets
- JSON and CSV
- NumPy
- Matplotlib
- Scikit-learn
- psutil
- pySerial

## Project structure

```text
.
├── read_data.py          # LiDAR acquisition and TCP server
├── collect_data.py       # TCP client, CSV storage and metrics
├── CalcLidarData.py      # LiDAR packet decoding
├── landmarks.py          # Landmark extraction and point cloud processing
└── README.md
```

## Requirements

The project uses Python 3 and the following packages:

```bash
pip install pyserial numpy matplotlib scikit-learn psutil
```

The acquisition stage requires:

- Raspberry Pi 3B.
- LD06 2D LiDAR sensor.
- Serial connection to the sensor.
- Network connectivity between the Raspberry Pi and the collection client.

## Running the project

### 1. Start the acquisition server

Connect the LD06 sensor to the Raspberry Pi and check the serial device configured in `read_data.py`.

```bash
python read_data.py
```

### 2. Start the data collection client

Configure the server address and port in `collect_data.py` to match the Raspberry Pi's reachable network address.

```bash
python collect_data.py
```

The client stores the received measurements in CSV files containing:

- Angle
- Distance
- X coordinate
- Y coordinate

It also records performance information, including processing time, CPU usage and memory usage.

### 3. Process the collected scans

Configure the input CSV paths and sensor displacement parameters in `landmarks.py`.

```bash
python landmarks.py
```

The processing functions can then be used to extract landmarks, transform scans, compare measurements and visualize combined point clouds.

## Current limitations

This repository represents an experimental implementation of 2D LiDAR mapping.

- Scan alignment relies on manually supplied displacement and rotation parameters.
- Landmark matching and point cloud combination are experimental.
- Acquisition and processing are implemented as separate stages.
- Serial device paths, network addresses and input data paths require configuration.
- The current implementation should not be considered a complete autonomous SLAM system.

## Motivation

This project was developed as part of an exploration of mobile robotics, embedded systems and indoor environment mapping.

It investigates how LiDAR measurements can be acquired using a Raspberry Pi 3B and subsequently processed to generate two-dimensional representations of indoor environments.

The project also explores the computational constraints involved in working with sensor data on small embedded platforms.
![alt text](https://github.com/MaduhCrema/Mapeamento-um-ambiente-utilizando-sensor-LiDAR-2D/blob/master/WhatsApp%20Image%202025-06-09%20at%2010.16.16.jpeg)

