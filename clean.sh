#!/bin/bash

###########################################################
#
# Name    : Cloud Launcher
# Authors : Ghassen MARRAKCHI <ghassenmarrakchi@gmail.com>
# Release : 0.1
#
###########################################################

###########################################################
#
# File : job_submission
# Description : A general submission script
# 
###########################################################

###########################################################
# 
# AUTHOR META DATA
AUTHOR_NAME="Ghassen MARRAKCHI"
AUTHOR_MAIL="ghassenmarrakchi@gmail.com"
# 
###########################################################

###########################################################
# 
# USER META DATA
USER_NAME="Ghassen MARRAKCHI"
USER_MAIL="ghassen.marrakchi@lipn.univ-paris13.fr"
# 
###########################################################

###########################################################
# 
# SCRIPT
# 
###############################
# # 
# # Remove build artefacts
rm -rf build/ dist/ .pytest_cache/ .mypy_cache/ tests/VerificationProject/
rm -rf .tox/ .coverage
# # 
###############################
# # 
# # Remove package metadata and bytecode
find . -name '*.egg-info' -type d -prune -exec rm -rf {} +
find . -name '__pycache__' -type d -prune -exec rm -rf {} +
# # 
# 
###########################################################
