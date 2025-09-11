import os
import argparse
import pickle
import traceback
import glob
from datetime import datetime

from llamas_pyjamas.Trace.traceLlamasMaster import run_ray_tracing
from llamas_pyjamas.config import BASE_DIR, OUTPUT_DIR, DATA_DIR, CALIB_DIR, BIAS_DIR, LUT_DIR
from llamas_pyjamas.Extract.extractLlamas import ExtractLlamas, save_extractions
import llamas_pyjamas.GUI.guiExtract as ge
from llamas_pyjamas.File.llamasIO import process_fits_by_color
from llamas_pyjamas.File.llamasRSS import update_ra_dec_in_fits
import llamas_pyjamas.Arc.arcLlamas as arc
from llamas_pyjamas.File.llamasRSS import RSSgeneration
from llamas_pyjamas.Utils.utils import count_trace_fibres, setup_logger
from llamas_pyjamas.Cube.cubeConstruct import CubeConstructor


_linefile = os.path.join(LUT_DIR, '')

def check_existing_calibrations(output_dir, config):
    """
    Check for existing calibration files and provide a summary.

    Parameters:
        output_dir (str): Main output directory
        config (dict): Configuration dictionary

    Returns:
        dict: Summary of existing calibration files
    """
    calibrations = {
        'traces': {'exists': False, 'files': [], 'path': ''},
        'flat_extractions': {'exists': False, 'files': [], 'path': ''},
        'arc_extractions': {'exists': False, 'files': [], 'path': ''},
        'wavelength_solutions': {'exists': False, 'files': [], 'path': ''},
        'throughput_files': {'exists': False, 'files': [], 'path': ''}
    }

    # Check trace files
    trace_dir = config.get('trace_output_dir', os.path.join(output_dir, 'traces'))
    if os.path.exists(trace_dir):
        trace_files = glob.glob(os.path.join(trace_dir, '*traces.pkl'))
        calibrations['traces']['exists'] = len(trace_files) > 0
        calibrations['traces']['files'] = trace_files
        calibrations['traces']['path'] = trace_dir

    # Check flat extractions
    flat_files = glob.glob(os.path.join(output_dir, '*flat*_extract.pkl'))
    calibrations['flat_extractions']['exists'] = len(flat_files) > 0
    calibrations['flat_extractions']['files'] = flat_files
    calibrations['flat_extractions']['path'] = output_dir

    # Check arc extractions and wavelength solutions
    if 'arc_file' in config:
        arc_basename = os.path.basename(config['arc_file']).replace('_mef.fits', '')
        arc_extract_file = os.path.join(output_dir, f'{arc_basename}_extract.pkl')
        arc_shifted_file = os.path.join(output_dir, f'{arc_basename}_extract_shifted.pkl')

        calibrations['arc_extractions']['exists'] = os.path.exists(arc_extract_file)
        calibrations['arc_extractions']['files'] = [arc_extract_file] if os.path.exists(arc_extract_file) else []
        calibrations['arc_extractions']['path'] = output_dir

        calibrations['wavelength_solutions']['exists'] = os.path.exists(arc_shifted_file)
        calibrations['wavelength_solutions']['files'] = [arc_shifted_file] if os.path.exists(arc_shifted_file) else []
        calibrations['wavelength_solutions']['path'] = output_dir

    # Check throughput files
    throughput_files = glob.glob(os.path.join(output_dir, '*_tp.pkl'))
    calibrations['throughput_files']['exists'] = len(throughput_files) > 0
    calibrations['throughput_files']['files'] = throughput_files
    calibrations['throughput_files']['path'] = output_dir

    return calibrations


def print_calibration_summary(calibrations):
    """Print a summary of existing calibrations."""
    print("\n" + "="*60)
    print("CALIBRATION FILES SUMMARY")
    print("="*60)

    for cal_type, info in calibrations.items():
        status = "✓ EXISTS" if info['exists'] else "✗ MISSING"
        count = len(info['files'])
        print(f"{cal_type.replace('_', ' ').title():<25} {status:<10} ({count} files)")
        if info['exists'] and count > 0:
            print(f"  Path: {info['path']}")
            for file in info['files'][:3]:  # Show max 3 files
                print(f"    - {os.path.basename(file)}")
            if count > 3:
                print(f"    ... and {count-3} more files")
    print("="*60 + "\n")

def parse_force_regenerate_option(config):
    """
    Parse force_regenerate option from config to determine which calibrations to regenerate.

    Parameters:
        config (dict): Configuration dictionary

    Returns:
        dict: Dictionary indicating which calibrations to force regenerate
    """
    force_regenerate = {
        'traces': False,
        'flat_extractions': False,
        'arc_extractions': False,
        'wavelength_solutions': False,
        'throughput_files': False
    }

    if 'force_regenerate' in config:
        force_list = config['force_regenerate']
        if isinstance(force_list, str):
            force_list = [force_list]

        for item in force_list:
            item = item.strip().lower()
            if item in ['all', '*']:
                for key in force_regenerate:
                    force_regenerate[key] = True
            elif item in force_regenerate:
                force_regenerate[item] = True
            elif item == 'traces':
                force_regenerate['traces'] = True
            elif item in ['flat', 'flats', 'flat_extractions']:
                force_regenerate['flat_extractions'] = True
            elif item in ['arc', 'arcs', 'arc_extractions']:
                force_regenerate['arc_extractions'] = True
            elif item in ['wavelength', 'wavelength_solutions', 'wl', 'wl_soln']:
                force_regenerate['wavelength_solutions'] = True
            elif item in ['throughput', 'throughput_files', 'tp']:
                force_regenerate['throughput_files'] = True

    return force_regenerate


def check_extraction_exists(science_file, extraction_dir):
    """
    Check if extraction files already exist for a given science file.

    Parameters:
        science_file (str): Path to the science FITS file
        extraction_dir (str): Directory where extractions are saved

    Returns:
        bool: True if extraction files exist, False otherwise
    """
    # Get the base name without extension
    base_name = os.path.splitext(os.path.basename(science_file))[0]
    # Remove _mef suffix if present
    if base_name.endswith('_mef'):
        base_name = base_name[:-4]

    # Check for extraction pickle file
    extraction_file = os.path.join(extraction_dir, f'{base_name}_extract.pkl')

    return os.path.exists(extraction_file)


def check_rss_exists(extraction_file, extraction_dir):
    """
    Check if RSS file already exists for a given extraction file.

    Parameters:
        extraction_file (str): Path to the extraction pickle file
        extraction_dir (str): Directory where RSS files are saved

    Returns:
        bool: True if RSS file exists, False otherwise
    """
    # Get the base name without extension
    base_name = os.path.splitext(os.path.basename(extraction_file))[0]
    # Remove _extract suffix if present
    if base_name.endswith('_extract'):
        base_name = base_name[:-8]

    # Check for RSS FITS file
    rss_file = os.path.join(extraction_dir, f'{base_name}_RSS.fits')

    return os.path.exists(rss_file)


def check_corrected_extraction_exists(extraction_file, extraction_dir):
    """
    Check if corrected extraction file already exists.

    Parameters:
        extraction_file (str): Path to the original extraction pickle file
        extraction_dir (str): Directory where corrected extractions are saved

    Returns:
        bool: True if corrected extraction exists, False otherwise
    """
    # Get the base name without extension
    base_name = os.path.splitext(os.path.basename(extraction_file))[0]
    # Remove _extract suffix if present
    if base_name.endswith('_extract'):
        base_name = base_name[:-8]

    # Check for corrected extraction pickle file
    corrected_file = os.path.join(extraction_dir, f'{base_name}_extract_corrected_extractions.pkl')

    return os.path.exists(corrected_file)


def check_cubes_exist(rss_file, cube_output_dir):
    """
    Check if cube files already exist for a given RSS file.

    Parameters:
        rss_file (str): Path to the RSS FITS file
        cube_output_dir (str): Directory where cubes are saved

    Returns:
        bool: True if cube files exist, False otherwise
    """
    # Get the base name without extension
    base_name = os.path.splitext(os.path.basename(rss_file))[0]
    # Remove _RSS suffix if present
    if base_name.endswith('_RSS'):
        base_name = base_name[:-4]

    # Check for cube files (typically one per channel: red, green, blue)
    cube_patterns = [
        os.path.join(cube_output_dir, f'{base_name}_red_cube.fits'),
        os.path.join(cube_output_dir, f'{base_name}_green_cube.fits'),
        os.path.join(cube_output_dir, f'{base_name}_blue_cube.fits')
    ]

    # Check if any cube files exist
    existing_cubes = [cube for cube in cube_patterns if os.path.exists(cube)]

    return len(existing_cubes) > 0




### This needs to be edited to handle a trace file per channel
#This has been independently tested
def generate_traces(red_flat, green_flat, blue_flat, output_dir, bias=None, reuse_existing=True, force_regenerate=False):

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    assert os.path.exists(red_flat), "Red flat file does not exist."
    assert os.path.exists(green_flat), "Green flat file does not exist."
    assert os.path.exists(blue_flat), "Blue flat file does not exist."

    # Check if trace files already exist
    if reuse_existing and not force_regenerate:
        expected_trace_files = []
        for channel in ['red', 'green', 'blue']:
            # Look for trace files with the expected naming pattern
            pattern = os.path.join(output_dir, f'LLAMAS_master_{channel}_*_traces.pkl')
            existing_files = glob.glob(pattern)
            expected_trace_files.extend(existing_files)

        if len(expected_trace_files) >= 24:  # Expecting 8 bench/side combinations × 3 channels
            print(f"Found {len(expected_trace_files)} existing trace files in {output_dir}. Skipping trace generation.")
            return
        else:
            print(f"Found {len(expected_trace_files)} trace files, but expecting ~24. Generating missing traces.")

    if force_regenerate:
        print("Force regenerating trace files...")

    run_ray_tracing(red_flat, outpath=output_dir, channel='red', use_bias=bias)
    run_ray_tracing(green_flat, outpath=output_dir, channel='green', use_bias=bias)
    run_ray_tracing(blue_flat, outpath=output_dir, channel='blue', use_bias=bias)
    print(f"Traces generated and saved to {output_dir}")

    return


###need to edit GUI extract to give custom output_dir
#currently designed to use skyflats
#only used for generating new wl solutions
def extract_flat_field(flat_file_dir, output_dir, use_bias=None, reuse_existing=True):

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Check if flat field extractions already exist
    if reuse_existing:
        flat_extraction_files = glob.glob(os.path.join(output_dir, '*flat*_extract.pkl'))
        if flat_extraction_files:
            print(f"Found {len(flat_extraction_files)} existing flat field extractions in {output_dir}. Skipping flat field extraction.")
            return

    ge.GUI_extract(flat_file_dir, output_dir=output_dir, use_bias=use_bias)

    return


def run_extraction(science_file, output_dir, use_bias=None, trace_dir=None):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    assert os.path.exists(science_file), "Science file does not exist."
    if type(science_file) is list:
        for file in science_file:
            assert os.path.exists(file), f"Science file {file} does not exist."
            extraction_file_path = ge.GUI_extract(file, output_dir=output_dir, use_bias=use_bias, trace_dir=trace_dir)
    else:
        assert os.path.exists(science_file), "Science file does not exist."
        extraction_file_path, _ = ge.GUI_extract(science_file, output_dir=output_dir, use_bias=use_bias, trace_dir=trace_dir)

    return  extraction_file_path


def calc_wavelength_soln(arc_file, output_dir, bias=None, reuse_existing=True):

    arc_picklename = os.path.join(output_dir, os.path.basename(arc_file).replace('_mef.fits', '_extract.pkl'))

    # Check if arc extraction already exists
    if reuse_existing and os.path.exists(arc_picklename):
        print(f"Found existing arc extraction: {arc_picklename}. Skipping arc extraction.")
    else:
        ge.GUI_extract(arc_file, use_bias=bias, output_dir=output_dir)

    # Check if shifted arc solution already exists
    shifted_picklename = arc_picklename.replace('_extract.pkl', '_extract_shifted.pkl')
    if reuse_existing and os.path.exists(shifted_picklename):
        print(f"Found existing shifted arc solution: {shifted_picklename}. Skipping arc shift calculation.")
    else:
        if not os.path.exists(arc_picklename):
            raise FileNotFoundError(f"Arc extraction file {arc_picklename} not found.")
        arc.shiftArcX(arc_picklename)

    # Load the arcdict
    with open(arc_picklename, 'rb') as fp:
        batch_data = pickle.load(fp)

    arcdict = ExtractLlamas.loadExtraction(arc_picklename)
    arcspec, metadata = arcdict['extractions'], arcdict['metadata']

    return arcdict



def relative_throughput(shift_picklename, flat_picklename, reuse_existing=True):

    # Check if throughput file already exists
    if reuse_existing:
        # The throughput file typically has '_shifted_tp.pkl' suffix
        throughput_file = shift_picklename.replace('.pkl', '_tp.pkl')
        if os.path.exists(throughput_file):
            print(f"Found existing throughput file: {throughput_file}. Skipping throughput calculation.")
            return throughput_file

    arc.fiberRelativeThroughput(flat_picklename, shift_picklename)
    ### need to add code in to return the name of the throughput file
    return


def correct_wavelengths(science_extraction_file, soln=None):
    if soln is None:
        # Load the reference arc dictionary if not provided
        arcdict = ExtractLlamas.loadExtraction(os.path.join(LUT_DIR, 'LLAMAS_reference_arc.pkl'))

    _science = ExtractLlamas.loadExtraction(science_extraction_file)
    extractions, metadata, primary_hdr = _science['extractions'], _science['metadata'], _science['primary_header']
    #print(f'extractions: {extractions}')
    #print(f'metadata: {metadata}')
    std_wvcal = arc.arcTransfer(_science, arcdict,)

    #print(f'std_wvcal: {std_wvcal}')
    #print(f'std_wvcal metadata: {std_wvcal.get("metadata", {})}')

    return std_wvcal, primary_hdr



def construct_cube(rss_files, output_dir, wavelength_range=None, dispersion=1.0, spatial_sampling=0.75):
    """
    Construct IFU data cubes from RSS files.

    Parameters:
        rss_files (str or list): Path to RSS FITS file(s)
        output_dir (str): Directory to save output cubes
        wavelength_range (tuple, optional): Min/max wavelength range for output cubes
        dispersion (float): Wavelength dispersion in Angstroms/pixel
        spatial_sampling (float): Spatial sampling in arcsec/pixel

    Returns:
        list: Paths to constructed cube files
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if isinstance(rss_files, str):
        rss_files = [rss_files]

    cube_files = []

    # Create a single logger for all cube construction
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    logger = setup_logger(__name__, f'CubeConstruct_{timestamp}.log')
    logger.info(f"Starting cube construction for {len(rss_files)} RSS files")

    for rss_file in rss_files:
        logger.info(f"Constructing channel cubes from RSS file: {rss_file}")
        print(f"Constructing channel cubes from RSS file: {rss_file}")

        # Pass the common logger to the constructor
        constructor = CubeConstructor(logger=logger)

        # Get base name for output files
        base_name = os.path.splitext(os.path.basename(rss_file))[0]

        # Construct one cube per channel
        channel_cubes = constructor.construct_cube_from_rss(
            rss_file,
            wavelength_range=wavelength_range,
            dispersion=dispersion,
            spatial_sampling=spatial_sampling
        )

        if channel_cubes:
            # Log which channels were found in this file
            logger.info(f"Found channels in {os.path.basename(rss_file)}: {list(channel_cubes.keys())}")

            # Save each channel cube
            saved_paths = constructor.save_channel_cubes(
                channel_cubes,
                output_prefix=os.path.join(output_dir, f"{base_name}"),
                header_info={'ORIGIN': 'LLAMAS Pipeline', 'SPAXELSZ': spatial_sampling},
                spatial_sampling=spatial_sampling
            )

            # Add saved paths to the list
            for channel, path in saved_paths.items():
                print(f"  - Channel {channel} cube saved: {path}")
                cube_files.append(path)
        else:
            print(f"  No valid channel cubes constructed for {rss_file}")

    return cube_files

def main(config_path):
    print("This is a placeholder for the reduce module.")
    # You can add functionality here as needed.
    config = {}
    reuse_calibrations = True  # Default to reusing existing calibrations

    with open(config_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):  # Skip empty lines and comments
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()

                # Handle quoted values
                if value.startswith('"') and value.endswith('"') or value.startswith("'") and value.endswith("'"):
                    value = value[1:-1]  # Remove quotes

                # Handle lists of quoted values
                elif ',' in value:
                    items = []
                    for item in value.split(','):
                        item = item.strip()
                        # Remove quotes from each item if present
                        if item.startswith('"') and item.endswith('"') or item.startswith("'") and item.endswith("'"):
                            item = item[1:-1]
                        items.append(item)
                    value = items

                config[key] = value

    # Check for reuse_calibrations setting in config
    if 'reuse_calibrations' in config:
        reuse_calibrations = config['reuse_calibrations'].lower() in ['true', '1', 'yes']

    # Check for skip_existing setting in config
    skip_existing = False
    if 'skip_existing' in config:
        skip_existing = config['skip_existing'].lower() in ['true', '1', 'yes']

    # Parse force regeneration options
    force_regenerate = parse_force_regenerate_option(config)

    print(f"Loaded configuration from {config_path}")
    print(f"Calibration reuse setting: {reuse_calibrations}")
    print(f"Skip existing extractions: {skip_existing}")
    if any(force_regenerate.values()):
        forced_items = [k for k, v in force_regenerate.items() if v]
        print(f"Force regenerating: {', '.join(forced_items)}")

    # Check for existing calibrations before starting
    if reuse_calibrations:
        existing_calibrations = check_existing_calibrations(config.get('output_dir', os.path.join(BASE_DIR, 'reduced')), config)
        print_calibration_summary(existing_calibrations)

    if not config.get('output_dir'):
        output_dir = os.path.join(BASE_DIR, 'reduced')
    else:
        output_dir = config.get('output_dir')
    os.makedirs(output_dir, exist_ok=True)


    #reuse_flats = reuse_calibrations and not force_regenerate['flat_extractions']
    #extract_flat_field(config.get('flat_file_dir'), config.get('output_dir'), use_bias=config.get('bias_file'), reuse_existing=reuse_flats)

    #reuse_throughput = reuse_calibrations and not force_regenerate['throughput_files']
    #relative_throughput(config.get('shift_picklename'), config.get('flat_picklename'), reuse_existing=reuse_throughput)

    #reuse_arcs = reuse_calibrations and not force_regenerate['arc_extractions'] and not force_regenerate['wavelength_solutions']
    #arcdict = calc_wavelength_soln(config['arc_file'], config.get('output_dir'), bias=config.get('bias_file'), reuse_existing=reuse_arcs)
    #config['arcdict'] = arcdict

    # Set default for trace_output_dir if not present
    if 'trace_output_dir' not in config:
        trace_path = os.path.join(output_dir, 'traces')
        os.makedirs(trace_path, exist_ok=True)
        config['trace_output_dir'] = trace_path
    else:
        trace_path = config['trace_output_dir']

    #set default for extraction_output_dir if not present
    if 'extraction_output_dir' not in config:
        extraction_path = os.path.join(output_dir, 'extractions')
        os.makedirs(extraction_path, exist_ok=True)
        config['extraction_output_dir'] = extraction_path
    else:
        extraction_path = config['extraction_output_dir']

    try:

        generate_traces(config.get('red_flat_file'), config.get('green_flat_file'), config.get('blue_flat_file'),
                       config.get('trace_output_dir'), bias=config.get('bias_file'),
                       reuse_existing=reuse_calibrations, force_regenerate=force_regenerate['traces'])

        # Check if the generated traces have the correct number of fibers
        print("Checking fiber counts in generated traces...")
        if not count_trace_fibres(config.get('trace_output_dir')):
            print("Generated traces have incorrect fiber counts. Using traces from CALIB_DIR instead.")
            config['trace_output_dir'] = CALIB_DIR
        else:
            print("Generated traces have correct fiber counts. Proceeding with new traces.")


       # Process science files by color if they're provided as a list
        if 'science_files' not in config:
            raise ValueError("No science files provided in the configuration.")

        if isinstance(config['science_files'], list):
            print(f'Found {len(config["science_files"])} science files to process.')

            skipped_count = 0
            processed_count = 0

            for i, science_file in enumerate(config['science_files']):
                print(f"Processing science file {i+1}/{len(config['science_files'])}: {science_file}")
                if not os.path.exists(science_file):
                    raise FileNotFoundError(f"Science file {science_file} does not exist.")

                # Check if extraction already exists and skip if requested
                if skip_existing and check_extraction_exists(science_file, extraction_path):
                    print(f" Skipping {os.path.basename(science_file)} - extraction already exists")
                    skipped_count += 1
                    continue

                # Process each science file by color
                print(f"Extracting {science_file}...")
                extracted_file = run_extraction(science_file, extraction_path, use_bias=config.get('bias_file'), trace_dir=config.get('trace_output_dir'))
                print(f"Extraction completed for {science_file}. Output file: {extracted_file}")
                processed_count += 1

            print(f"\nExtraction Summary:")
            print(f"  Processed: {processed_count} files")
            print(f"  Skipped: {skipped_count} files")
            print(f"  Total: {len(config['science_files'])} files")
        else:
            # Single science file case
            if skip_existing and check_extraction_exists(config.get('science_files'), extraction_path):
                print(f"  ⏭️  Skipping {os.path.basename(config.get('science_files'))} - extraction already exists")
            else:
                extracted_file = run_extraction(config.get('science_files'), extraction_path, use_bias=config.get('bias_file'), trace_dir=config.get('trace_output_dir'))
                print(f"Extraction completed. Used traces {config.get('trace_output_dir')} Output file: {extracted_file}")

        # print("Correcting wavelengths in the extracted file...")
        # correction_path = os.path.join(extraction_path, extracted_file)
        pkl_files = [os.path.join(extraction_path, f) for f in os.listdir(extraction_path) if f.endswith('.pkl') and 'corrected' not in f]

        # Track newly generated RSS files for RA/Dec update
        newly_generated_rss_files = []

        for index, file in enumerate(pkl_files):
            print(f"Processing extraction file {index+1}/{len(pkl_files)}: {file}")
            correction_path = file
            if not os.path.exists(correction_path):
                raise FileNotFoundError(f"Extraction file {correction_path} does not exist.")

            # Check if RSS file already exists and skip if requested
            base_name = os.path.splitext(os.path.basename(file))[0]
            rss_output_file = os.path.join(extraction_path, f'{base_name}_RSS.fits')

            if skip_existing and check_rss_exists(file, extraction_path):
                print(f"  ⏭️  Skipping RSS generation for {os.path.basename(file)} - RSS file already exists")
                continue

            # Check if corrected extractions already exist
            corrected_savefile = os.path.join(extraction_path, f'{base_name}_corrected_extractions.pkl')

            if skip_existing and check_corrected_extraction_exists(file, extraction_path):
                print(f"  ⏭️  Skipping wavelength correction for {os.path.basename(file)} - corrected extraction already exists")
            else:
                # Correct wavelengths for each extraction file
                corr_extractions, primary_hdr = correct_wavelengths(correction_path, soln=config.get('arcdict'))
                corr_extraction_list = corr_extractions['extractions']

                # Save the corrected extractions using the current file's base name
                save_extractions(corr_extraction_list, primary_header=primary_hdr, savefile=corrected_savefile, save_dir=extraction_path, prefix='LLAMASExtract_batch_corrected')

            # Generate RSS file (only if corrected extraction exists)
            if os.path.exists(corrected_savefile):
                # Create a logger for RSS generation
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                rss_logger = setup_logger(__name__, f'RSSgeneration_{timestamp}.log')
                rss_logger.info(f"Starting RSS generation for {base_name}")

                #RSS generation
                rss_gen = RSSgeneration(logger=rss_logger)
                rss_gen.generate_rss(corrected_savefile, rss_output_file)
                rss_logger.info(f"RSS file generated: {rss_output_file}")
                print(f"RSS file generated: {rss_output_file}")

                # Track for RA/Dec update
                newly_generated_rss_files.append((rss_output_file, rss_logger))

        # Update RA and Dec in newly generated RSS files
        for rss_file, logger in newly_generated_rss_files:
            update_ra_dec_in_fits(rss_file, logger=logger)

        # Cube construction from RSS files
        print("Constructing cubes from RSS files...")
        rss_files = [os.path.join(extraction_path, f) for f in os.listdir(extraction_path) if f.endswith('_RSS.fits')]

        if 'cube_output_dir' not in config:
            cube_output_dir = os.path.join(output_dir, 'cubes')
        else:
            cube_output_dir = config.get('cube_output_dir')
        os.makedirs(cube_output_dir, exist_ok=True)

        if rss_files:
            cubes_to_process = []
            skipped_cube_count = 0

            # Check which RSS files need cube generation
            for rss_file in rss_files:
                if skip_existing and check_cubes_exist(rss_file, cube_output_dir):
                    print(f"  ⏭️  Skipping cube generation for {os.path.basename(rss_file)} - cubes already exist")
                    skipped_cube_count += 1
                else:
                    cubes_to_process.append(rss_file)

            if cubes_to_process:
                cube_files = construct_cube(
                    cubes_to_process,
                    cube_output_dir,
                    wavelength_range=config.get('wavelength_range'),
                    dispersion=config.get('dispersion', 1.0),
                    spatial_sampling=config.get('spatial_sampling', 0.75)
                )
                print(f"Cubes constructed: {cube_files}")

                print(f"\nCube Construction Summary:")
                print(f"  Processed: {len(cubes_to_process)} RSS files")
                print(f"  Skipped: {skipped_cube_count} RSS files")
                print(f"  Total RSS files: {len(rss_files)}")
            else:
                print("All cube files already exist - no cube construction needed")
        else:
            print("No RSS files found for cube construction")



    except Exception as e:
        traceback.print_exc()
        print(f"An error occurred: {e}")




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reduce module placeholder")
    parser.add_argument('config_file', type=str, help='Path to the configuration file')
    args = parser.parse_args()


    main(args.config_file)

