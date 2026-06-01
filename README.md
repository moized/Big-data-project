# Flight Anomaly Detection & Trajectory Analysis Using PySpark and DBSCAN

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Apache Spark 3.x](https://img.shields.io/badge/Apache%20Spark-3.x-orange.svg)](https://spark.apache.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An end-to-end distributed data science pipeline designed to detect operational aviation anomalies, sensor faults, and safety corridor deviations during the critical approach phase using open-source Automatic Dependent Surveillance-Broadcast (ADS-B) telemetry.

---

## 🌌 System Landscape & High-Level Big Picture

Modern air traffic monitoring systems ingest massive, high-velocity streams of transponder data. Processing this volume requires distributed computation frameworks paired with density-based spatial clustering to group flight patterns and flag outliers natively without predefined label requirements.

This project implements a hybrid architecture combining **PySpark-driven distributed data engineering**, **localized Spatial Partitioning**, **Unsupervised Density Clustering (DBSCAN)**, and **Multi-Variate Statistical Validation (Mahalanobis Distance)** to isolate high-risk flight vectors.
