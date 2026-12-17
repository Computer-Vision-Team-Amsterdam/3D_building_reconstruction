"""
The first stage of the pipeline determines — within a captured panoramic image
sequence — the texture region for each building (pand_id) to be reconstructed.

There are three input sources used in this stage: BAG building footprint data,
panoramic images, and GNSS/INS sensor values. The initial GNSS/INS sensor
specifies the camera’s geospatial location and orientation information that
correspond to each of the panoramic images.

NOTE: Change the variables BBOX_REGION and PANORAMA_YEAR to your own settings!
"""

import shapely.geometry as sg

# External Python files
from stage_1.facade_extraction import FacadeExtractor

# Target area
BBOX_REGION = [122300.00, 486475.48, 122400.00, 486628.78]

# Panorama image settings
PANORAMA_YEAR = 2025  # Panorama data year
PANORAMA_QUALITY = "medium"  # Panorama download size: "small", "medium", "full"
CAMERA_HEIGHT = 2.15  # Height of the camera mounted on the car

# Texture settings
TEXTURE_RESOLUTION = 50  # Pixels per meter
MIN_DISTANCE = 1.7  # Minimum allowed distance (in m) of camera to building
MAX_DISTANCE = 10  # Maximum allowed distance (in m) of camera to building
MIN_FACADE_LENGTH = 1.0  # Minimum length (in m) for a facade segment to be extracted
MAX_FACADE_LENGTH = (
    20.0  # Maximum length (in m) for a facade segment before splitting into parts
)
MAX_FACADE_HEIGHT = 25.0  # Height cut-off (in m)
MAX_VIEWING_ANGLE = 0.2  # Max viewing angle (in rad), measured from panorama location to middle of facade segment

# Building settings
MIN_BUILDING_AREA = 15  # Minimum size of a building to be considered
MAX_BUILDING_AREA = float("inf")  # Maximum size of a building to be considered

# Source of building geometry, either "bag" or "bgt"
BUILDING_SOURCE = "bgt"

IMAGES_OUTPUT = "texture_output/"
OUTPUT_NAME = "output_stage1"


def save_results(df):
    """Save results of extracted facade textures for use in stage_2"""
    df_output = df[
        ["pand_id", "visible_point_one", "visible_point_two", "texture_filename"]
    ]
    compression_opts = dict(method="zip", archive_name=OUTPUT_NAME + ".csv")
    df_output.to_csv(OUTPUT_NAME + ".zip", index=False, compression=compression_opts)


def main():
    """
    Identify, rectify and extract the texture region of buildings from a
    panoramic image sequence.
    """

    target_area = sg.box(*BBOX_REGION)

    facade_extractor = FacadeExtractor(
        target_area=target_area,
        panorama_year=PANORAMA_YEAR,
        texture_output_folder=IMAGES_OUTPUT,
        panorama_quality=PANORAMA_QUALITY,
        camera_height=CAMERA_HEIGHT,
        texture_resolution=TEXTURE_RESOLUTION,
        min_building_area=MIN_BUILDING_AREA,
        max_building_area=MAX_BUILDING_AREA,
        min_building_distance=MIN_DISTANCE,
        max_building_distance=MAX_DISTANCE,
        min_facade_length=MIN_FACADE_LENGTH,
        max_facade_length=MAX_FACADE_LENGTH,
        max_facade_height=MAX_FACADE_HEIGHT,
        max_viewing_angle=MAX_VIEWING_ANGLE,
        building_source=BUILDING_SOURCE,
    )

    facade_df = facade_extractor.run()

    save_results(facade_df)


if __name__ == "__main__":
    main()
