This data release complements the following manuscript: Goldberg, D.E., Melgar, D., Koch, P., Hunsinger, H.E., & Riquelme, S., 2026, By Land and Sea: Improving USGS Fault Slip Models with Tsunami Observations. Seismological Research Letters. XX, 1–10, https://doi.org/10.1785/0220260246. 

Included are the input data, model parameters, and model outputs for four slip models relating to the 2025 Mw8.8 Kamchatka earthquake (us6000qw60). 

Input Data: 
Data are given in the necessary formats for the NEIC finite fault modeling software. Pre-processed waveform data (see sampling_filter.json) are given in Seismic Analysis Code (SAC) format. Static data are given in text format. Available data include teleseismic broadband arrivals (P, SH, RAYLEIGH, and LOVE), Deep-ocean Assessment and Reporting of Tsunamis (DART), static Global Navigation Satellite Systems (GNSS; STATIC/gnss_data), and downsampled Interferometric Synthetic Aperture Radar (InSAR; STATIC/p[track]_date1-date2_resampled_onshore.txt).

Model Parameters:
• annealing_prop.json: Parameters relating to the simulated annealing process
• dart_waves.json: DART wave observations included in the inversion and their weights
• imagery_data.json: Imagery scenes used in the inversion. Also includes the observation weight and the ramp type (none, static, linear, bilinear, or quadratic)
• model_space.json: Describes how fault segments connect (if applicable) and limits maximum slip and slip at fault edges, if desired
• sampling_filter.json: Describes filter parameters used in data processing
• segments_data.json: Fault orientation parameters including strike, dip, number of subfaults and their dimensions, and hypocenter location on the fault 
• static_data.json: Static GNSS (north, east, vertical) displacement observations, standard deviations and weight used in the inversion
• surf_waves.json: Teleseismic surface wave observations (Rayleigh [BHZ] and Love [BHT]) included in the inversion and their weights
• tele_waves.json: Teleseismic body wave observations (P [BHZ] and SH [BHT]) included in the inversion and their weights
• tensor_info.json: Centroid moment tensor and hypocenter information 
• velmodel_data.json: 1-dimensional velocity structure used for local Green’s function calculations
 
Model Output (Inversion Solution and Figures): 
The attachments contain the results from four models: DART_Only.zip, Teleseismic_and_DART.zip, Teleseismic_Only.zip and Terrestrial.zip (i.e., teleseismic, GNSS, and InSAR).

Files listed below are available for each of the four models.
• Map.png: Map view of finite fault model. Model fault area is outlined in black, with red line indicating the updip edge of each fault segment. Epicenter is denoted by a star. Major tectonic boundaries are delineated in white. Static GNSS observations are shown as black arrows, with synthetic model fits in red.
• MomentRate.png: Moment rate function. If present, dashed red line indicates the interpreted end of rupture. Mr: moment rate, M0: seismic moment, Mw: moment magnitude.
• SlipDist_plane?.png: Fault-perpendicular view of modeled slip distribution, with hypocenter denoted by white star and rupture front contours plotted every 10 s. The integer in the place of the '?' denotes different fault segments. In these models, plane0 is the shallowest, followed by plane1 and plane 2. These plots are not to scale.
• us6000qw60.fsp: Inversion solution in the SRCMOD Finite Source Parameter (FSP) ASCII text format.
• us6000qw60.param: Inversion solution in static PARAM ASCII text file format.

Plots of the data fits are available with the relevant model(s) in parentheses:
• DART_waves.png: DART tsunami waveform fits (observations in black, model fits in red) in meters (DART_Only.zip and Teleseismic_and_DART.zip).
• Imagery_*_fit.png: InSAR down-sampled observations (top left), model synthetics (top center), misfit (top right), observations - ramp (bottom left), synthetic - ramp (bottom center) and modeled static ramp (bottom right). Black boxes show the modeled fault planes with red lines indicating the updip edge. InSAR path and observation dates are given in the filename (Terrestrial.zip).
• Love_surf_waves.png: Love wave fits (observations in black, model fits in red) in millimeters (Teleseismic_and_DART.zip, Teleseismic_Only.zip, Terrestrial.zip).
• P_body_waves.png: P wave fits (observations in black, model fits in red) in nanometers (Teleseismic_and_DART.zip, Teleseismic_Only.zip, Terrestrial.zip).
• Rayleigh_surf_waves.png: Rayleigh wave fits (observations in black, model fits in red) in millimeters (Teleseismic_and_DART.zip, Teleseismic_Only.zip, Terrestrial.zip). 
• SH_body_waves.png: SH wave fits (observations in black, model fits in red) in nanometers (Teleseismic_and_DART.zip, Teleseismic_Only.zip, Terrestrial.zip).

Data and Data Processing Citations: 
Broadband seismic data are from globally distributed seismometers from the following networks: 
• GEOFON Data Centre, 1993, GEOFON Seismic Network. GFZ Data Services, https://doi.org/10.14470/TR560404.
• Albuquerque Seismological Laboratory (ASL)/USGS, 1990, United States National Seismic Network. International Federation of Digital Seismograph Networks, https://doi.org/10.7914/SN/US.
• EarthScope Consortium, 1986, Global Seismograph Network - II. International Federation of Digital Seismograph Networks, https://doi.org/10.7914/SN/II.
• Albuquerque Seismological Laboratory (ASL)/USGS, 1980, US Geological Survey Networks. International Federation of Digital Seismograph Networks, https://doi.org/10.7914/SN/GS.
• Institut de physique du globe de Paris (IPGP); École et Observatoire des sciences de la Terre de Strasbourg (EOST), 1982, GEOSCOPE, French Global Network of broad band seismic stations. Institut de physique du globe de Paris, Université Paris Cité, https://doi.org/10.18715/GEOSCOPE.G.
• Albuquerque Seismological Laboratory/USGS, 1988, Global Seismograph Network (GSN - IRIS/USGS). International Federation of Digital Seismograph Networks, https://doi.org/10.7914/SN/IU.

DART data are available from the National Oceanic and Atmospheric Administration: 
• National Oceanic and Atmospheric Administration, 2005, Deep-Ocean Assessment and Reporting of Tsunamis (DART(R)) [Dataset]. NOAA National Centers for Environmental Information, https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ngdc:G10068.

InSAR data were collected and distributed by the European Space Agency (ESA) and were accessed via the Alaska Satellite Facility (ASF; https://search.asf.alaska.edu/) 
• Rosen, P. A., Gurrola, E. M., Agram, P., Cohen, J., Lavalle, M., Riel, B. V., Fattahi, H., Aivazis, M. A. G., Simons, M. & Buckley, S. M., 2018, The InSAR Scientific Computing Environment 3.0: A Flexible Framework for NISAR Operational and User-Led Science Processing. IGARSS 2018 - 2018 IEEE International Geoscience and Remote Sensing Symposium, 4897–4900, https://doi.org/10.1109/IGARSS.2018.8517504.
• Lohman, R. B., & Simons, M., 2005, Some thoughts on the use of InSAR data to constrain models of surface deformation: Noise structure and data downsampling. Geochemistry, Geophysics, Geosystems, 6(1), https://doi.org/10.1029/2004GC000841.

Static GNSS data were processed and made available by the following:
• Blewitt, G., Hammond, W. C., & Kreemer, C., 2018, Harnessing the GPS data explosion for interdisciplinary science. Eos, 99, https://doi.org/10.1029/2018EO104623.
• Mikhailov, V. O., Konvisar, A. M., Smirnov, V. B., Timoshkina, E. P., Titkov, N. N., Khairetdinov, S. A., & Chebrov, D. V., 2025, The Rupture Surface Model of the July 29, 2025 Mw 8.8 Kamchatka Earthquake Based on Satellite Geodesy and Interferometry Data. Doklady Earth Sciences, 525(2), 35, https://doi.org/10.1134/S1028334X25608752.