import os

# Set options and compile model
CANINT = '1'
CANMOD = '1'
CANRAD = '1'
CANUNL = '1'
f = open('src/OPTS.h','w')
f.write('#define CANINT '+CANINT+' \n')  # canopy interception of snow
f.write('#define CANMOD '+CANMOD+' \n')  # number of forest canopy layers
f.write('#define CANRAD '+CANRAD+' \n')  # canopy radiative properties
f.write('#define CANUNL '+CANUNL+' \n')  # unloading of canopy snow
f.write('#define ALBEDO 2 \n')           # snow albedo
f.write('#define CONDCT 1 \n')           # snow thermal conductivity
f.write('#define DENSTY 1 \n')           # snow density
f.write('#define EXCHNG 1 \n')           # turbulent exchange
f.write('#define HYDROL 1 \n')           # snow hydraulics
f.write('#define SGRAIN 1 \n')           # snow grain growth
f.write('#define SNFRAC 1 \n')           # snow cover fraction
f.write('#define ZOFFST 1 \n')           # measurement height offset
f.close()
os.system('./compil.sh')

# Set parameter values in namelist to replace defaults
f = open('nlst','w')
f.write('&params \n') 
f.write('/ \n')
f.close()

# Delete any start file if not starting from a spinup
os.system('rm -f start')

# Creat output directory if it does not already exist
os.system('mkdir -p output')

# Run FSM2 a month at a time for a range of years
# Copy dump file for start of next month and archive output
frst_year = 2018
last_year = 2026
for y in range(frst_year,last_year+1):
    for m in range(1,13):
        year = str(y)
        month = str(m)
        if m<10: month = '0' + month
        driving = '/scratch/s1803229/fsm2_flux/S01/'+year+'_'+month+'/driving_data.nc'
        if os.path.exists(driving):
            print('Running FSM2 for ' + year + ' ' + month)
            os.system('ln -s -f ' + driving + ' driving_data.nc')
            os.system('./FSM2 < nlst')
            os.system('mv dump start')
            os.system('mv FSM2out.nc /scratch/s1803229/fsm2_results_re/FSM2out'+year+'_'+month+'.nc')
