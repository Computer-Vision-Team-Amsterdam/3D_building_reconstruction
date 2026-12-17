import os
import time
from math import isnan, pi
from typing import Any, Dict, List, Optional

import geopandas as gpd
import pandas as pd
import shapely.geometry as sg

from stage_1.src import api_request, array_math, extract_texture, visible_view


class FacadeExtractor:
    """
    Extract facade textures for a given target area with specified settings. For
    an overview of the steps involved see the `run` method.

    Parameters
    ----------
    target_area: sg.Polygon
        Area for which to extract facade textures (in Amersfoort/RD
        coordinates).
    panorama_year: int
        Panorama data year (e.g. 2025).
    texture_output_folder: str
        Folder where extracted textures will be saved.
    texture_output_format: str = "jpeg"
        Image file format for textures (compatible with PIL).
    panorama_quality: str = "medium"
        Panorama download size: "small", "medium", "full"
    camera_height: float = 2.0
        Height of the camera sensor (in m) above ground level.
    texture_resolution: int = 30
        In pixels per meter.
    min_building_area: float = 15.0
        Minimum size (in m^2) of a building to be considered.
    max_building_area: float = 400.0
        Maximum size (in m^2) of a building to be considered.
    min_building_distance: float = 1.7
        Minimum allowed distance (in m) of camera to building.
    max_building_distance: float = 9.0
        Maximum allowed distance (in m) of camera to building.
    min_facade_length: float = 1.0
        Minimum length (in m) for a facade segment to be extracted.
    max_facade_length: float = 20.0
        Maximum length (in m) for a facade segment before splitting into parts.
    max_facade_height: float = 50
        Height cut-off (in m).
    max_viewing_angle: float = 0.2
        Max viewing angle (in rad), measured from panorama location to middle of
        facade segment.
    building_simplifaction_tolerance: float = 0.1
        Simplification tolerance for Shapely operation.
    building_source: str = "bag"
        Source of building geometry, either "bag" or "bgt"
    """

    def __init__(
        self,
        target_area: sg.Polygon,
        panorama_year: int,
        texture_output_folder: str,
        texture_output_format: str = "jpeg",
        panorama_quality: str = "medium",
        camera_height: float = 2.0,
        texture_resolution: int = 30,
        min_building_area: float = 15.0,
        max_building_area: float = 400.0,
        min_building_distance: float = 1.7,
        max_building_distance: float = 9.0,
        min_facade_length: float = 1.0,
        max_facade_length: float = 20.0,
        max_facade_height: float = 50,
        max_viewing_angle: float = 0.2,
        building_simplifaction_tolerance: float = 0.1,
        building_source: str = "bag",
    ):
        self.target_area = target_area
        self.panorama_year = panorama_year
        self.panorama_quality = panorama_quality
        self.texture_output_folder = texture_output_folder
        self.texture_output_format = texture_output_format.strip(".").lower()
        self.camera_height = camera_height
        self.texture_resolution = texture_resolution
        self.min_building_area = min_building_area
        self.max_building_area = max_building_area
        self.min_building_distance = min_building_distance
        self.max_building_distance = max_building_distance
        self.min_facade_length = min_facade_length
        self.max_facade_length = max_facade_length
        self.max_facade_height = max_facade_height
        self.max_viewing_angle = max_viewing_angle
        self.building_simplifaction_tolerance = building_simplifaction_tolerance
        self.building_source = building_source
        self.state = 0

        if not os.path.exists(self.texture_output_folder):
            print(f"Creating output folder {self.texture_output_folder}")
            os.makedirs(self.texture_output_folder)
        else:
            print(
                f"Warning: 'texture_output_folder' {self.texture_output_folder} already exists."
            )

    def run(self) -> Optional[pd.DataFrame]:
        """
        Run the extraction process:
        1. Gather building and panorama metadata from various APIs;
        2. Identify building edges that are visible from at least one panorama image;
        3. Drop duplicate edges (visible in multiple images);
        4. Extract facade textures from panorama images.

        Result is a DataFrame with metadata (or None if no buildings are
        visible). Facade textures are saved in teh folder specified.
        """
        print("--- Start ---")

        # Start timer
        start_time = time.time()

        print("Step 1: Gather metadata for buildings and panoramas in target area.")
        self.gather_data()

        if len(self.buildings_gdf) == 0:
            print("No buildings in target area. Stopping.")
            return None
        if len(self.panos_gdf) == 0:
            print("No panoramas in target area. Stopping.")
            return None

        print("Step 2: Identify visible building edges in range of a panorama images.")
        facade_df = self.get_visible_building_edges()

        if len(facade_df) == 0:
            print("No facades in range of panoramas. Stopping.")
            return None

        print("Step 3: Drop duplicate facade textures.")
        # Drop duplicate facade rows, keep the ones with shortest distance.
        facade_df = (
            facade_df.sort_values("distance", ascending=True)
            .drop_duplicates(subset=["visible_point_one", "visible_point_two"])
            .sort_index()
            .reset_index(drop=True)
        )

        print("Step 4: Extract facade textures from panoramic images.")
        self.extract_facade_texture(facade_df)

        print(f"--- {(time.time() - start_time):.2f} seconds ---")

        return facade_df

    def gather_data(self) -> None:
        """Gather required building and panorama metadata from various APIs."""

        print("Gathering building metadata in target area...")
        buildings_gdf = api_request.get_buildings_in_area(
            target_area=self.target_area, source=self.building_source
        )
        building_count = len(buildings_gdf)
        self.buildings_gdf = buildings_gdf.explode(ignore_index=True)
        print(f"{building_count} buildings found ({len(self.buildings_gdf)} parts)")

        print("Gathering panorama metadata in target area...")
        pano_target_area = self.target_area.buffer(self.max_building_distance + 0.1)
        self.panos_gdf = api_request.get_panos_in_area(
            target_area=pano_target_area,
            mission_year=self.panorama_year,
            image_quality=self.panorama_quality,
        )
        print(f"{len(self.panos_gdf)} panoramas found")

        self.state = 1

    def _get_admissible_buildings(self, pano_location: sg.Point) -> gpd.GeoDataFrame:
        """
        Filter building geometries based on their validity according to the
        specified settings.
        """
        buildings_in_range = self.buildings_gdf[
            self.buildings_gdf.distance(pano_location)
            <= self.max_building_distance + 0.1
        ].copy()

        admissible_buildings = buildings_in_range[
            (buildings_in_range.area >= self.min_building_area)
            & (buildings_in_range.area <= self.max_building_area)
        ]

        admissible_buildings = admissible_buildings[
            (
                admissible_buildings.exterior.distance(pano_location)
                >= self.min_building_distance
            )
            & ~admissible_buildings.intersects(pano_location)
        ]

        admissible_buildings["geometry"] = admissible_buildings.simplify(
            tolerance=self.building_simplifaction_tolerance, preserve_topology=True
        )

        admissible_buildings["geometry"] = admissible_buildings.segmentize(
            max_segment_length=self.max_facade_length
        )

        return admissible_buildings

    def _get_facade_coordinates(
        self,
        buildings: gpd.GeoDataFrame,
        visibility_polygon: sg.Polygon,
        pano_id: str,
        pano_location: sg.Point,
        image_url: str,
        facade_data: List[Dict[str, Any]],
    ) -> None:
        """Get the facade segments that are visible in a given panorama image.
        The supplied facade_data list will be appended in place."""

        for building in buildings.itertuples():
            # Get all the points from this polygon that are in the visibility polygon
            visible_segments = visible_view.segments_in_visibility_polygon(
                building.geometry, visibility_polygon, pano_location
            )

            # If there are fewer than two visible points for a building we skip (no facade)
            if len(visible_segments) == 0:
                continue

            texture_height_irl = float(building.building_height) - float(
                building.ground_elevation
            )
            if isnan(texture_height_irl) or (
                texture_height_irl >= self.max_facade_height
            ):
                texture_height_irl = self.max_facade_height

            for i, segment in enumerate(visible_segments):
                new_data: Dict[str, Any] = dict()

                # Calculate the distance between two points
                vector_facade = array_math.get_vector(segment[0], segment[1])
                facade_length = array_math.get_vector_length(vector_facade)

                # Validation 1. The length of a "normal" facade is at least more than 2 meters
                if facade_length < self.min_facade_length:
                    # Go to next iteration of for loop, check for other buildings in same panorama
                    continue

                # Distance observer to middlepoint
                midpoint = array_math.get_midpoint(segment)
                vector_distance = array_math.get_vector_length(
                    array_math.get_vector(midpoint, (pano_location.x, pano_location.y))
                )

                # Validation 2. Errors are found in the rectification process when the distance is above 9
                if vector_distance > self.max_building_distance:
                    # Go to next iteration of for loop, check for other buildings in same panorama
                    continue

                # Viewing angle to facade (90 degrees = 0.5pi means straight view)
                viewing_angle = array_math.get_viewing_angle(
                    segment, (pano_location.x, pano_location.y)
                )

                # Validation 3. If the viewing angle deviates too much (from 90 degrees) the rectification will fail
                if ((0.5 + self.max_viewing_angle) * pi < abs(viewing_angle)) or (
                    abs(viewing_angle) < (0.5 - self.max_viewing_angle) * pi
                ):
                    continue

                # Fill dict after all the validation checks
                new_data["pand_id"] = str(building.bag_id)
                new_data["visible_point_one"] = tuple(segment[0])  # TODO why a tuple
                new_data["visible_point_two"] = tuple(segment[1])
                new_data["pano_id"] = pano_id
                new_data["pano_image_url"] = image_url
                new_data["observer"] = (
                    pano_location.x,
                    pano_location.y,
                    self.camera_height,
                )
                new_data["distance"] = vector_distance
                new_data["viewing_angle"] = viewing_angle
                new_data["texture_height_irl"] = texture_height_irl
                new_data["texture_filename"] = (
                    str(building.bag_id) + "_" + pano_id + "_" + str(i)
                )

                facade_data.append(new_data)

    def get_visible_building_edges(self) -> Optional[pd.DataFrame]:
        """
        Identify the building edges that are visible in each panorama image.
        """
        if self.state < 1:
            print("ERROR: you must run .gather_data() before this step.")
            return None

        facade_data: List[Dict[str, Any]] = list()

        for pano in self.panos_gdf.itertuples():
            pano_id = pano.pano_id
            image_url = pano.image_url
            pano_location = pano.geometry

            admissible_buildings = self._get_admissible_buildings(
                pano_location=pano_location
            )

            if len(admissible_buildings) == 0:
                # print(
                #     "No admissible building polygons in range. Go to the next panorama"
                # )
                continue

            # Get the Visibility Polygon for observer
            visibility_polygon = visible_view.get_visibility_polygon(
                observer=pano_location, polygons=admissible_buildings.geometry.to_list()
            )

            # Get the visible facades
            self._get_facade_coordinates(
                buildings=admissible_buildings,
                visibility_polygon=visibility_polygon,
                pano_id=pano_id,
                pano_location=pano_location,
                image_url=image_url,
                facade_data=facade_data,
            )

        self.state = 2

        return pd.DataFrame(facade_data)

    def extract_facade_texture(self, df: pd.DataFrame) -> None:
        """
        Extract facade textures from panorama images for the identified visible edges.
        """
        if self.state < 2:
            print("ERROR: you must run .get_visible_building_edges() before this step.")
            return None

        for group_name, df_group in df.groupby(by="pano_image_url"):
            # Get the panoramic image
            source_image = api_request.download_pano_image(group_name)
            if source_image is not None:
                # Iterate over the rows that are inside a group
                for _, row in df_group.iterrows():
                    # Create the facade texture
                    image_file = extract_texture.export_facade_to_texture(
                        (row["visible_point_one"], row["visible_point_two"]),
                        self.texture_resolution,
                        row["texture_height_irl"],
                        self.camera_height,
                        source_image,
                        row["observer"],
                    )
                    # Save the facade texture
                    filename = (
                        row["texture_filename"] + "." + self.texture_output_format
                    )
                    image_file.save(
                        os.path.join(self.texture_output_folder, filename),
                        self.texture_output_format,
                    )
        self.state = 3
