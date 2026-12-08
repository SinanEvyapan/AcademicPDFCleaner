#!/bin/bash
# Double-click this file in Finder to install AcademicPDFCleaner.
cd "$(dirname "$0")" || exit 1
./install_mac.sh
status=$?
echo
read -r -p "Kapatmak için Enter'a basın / Press Enter to close. " _
exit $status
