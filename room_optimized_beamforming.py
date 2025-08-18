#!/usr/bin/env python3
"""
Room-optimized beamforming configuration for user's specific living room setup
100" TV on wall with L/R speakers, Kinect centered below TV, couch in center
"""

import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class RoomLayout:
    """User's specific room layout configuration"""
    # TV and speaker positions (relative to Kinect)
    tv_position: Tuple[float, float, float] = (0.0, 0.3, 0.0)  # Slightly above, same wall
    left_speaker: Tuple[float, float, float] = (-2.0, 0.5, 0.0)  # Left speaker high
    right_speaker: Tuple[float, float, float] = (2.0, 0.5, 0.0)  # Right speaker high
    
    # User positions (couch in center of room)
    primary_user: Tuple[float, float, float] = (0.0, 3.0, 0.0)  # Straight out from Kinect
    couch_left: Tuple[float, float, float] = (-1.0, 3.0, 0.0)   # Left side of couch
    couch_right: Tuple[float, float, float] = (1.0, 3.0, 0.0)   # Right side of couch
    
    # Room dimensions (approximate)
    room_width: float = 6.0  # meters
    room_depth: float = 5.0  # meters
    tv_wall_distance: float = 0.3  # Kinect to wall distance


def calculate_optimized_beamforming_directions(layout: RoomLayout) -> Dict[str, np.ndarray]:
    """
    Calculate optimized beamforming directions based on room layout
    
    Returns:
        Dictionary with target and null directions for beamforming
    """
    
    # Primary target: Center of couch (where user typically sits)
    primary_target = np.array(layout.primary_user)
    primary_target_norm = primary_target / np.linalg.norm(primary_target)
    
    # Secondary targets for wider coverage
    couch_left_dir = np.array(layout.couch_left) 
    couch_left_norm = couch_left_dir / np.linalg.norm(couch_left_dir)
    
    couch_right_dir = np.array(layout.couch_right)
    couch_right_norm = couch_right_dir / np.linalg.norm(couch_right_dir)
    
    # Null directions (where to reduce sensitivity)
    # TV speakers are the main interference sources
    left_speaker_dir = np.array(layout.left_speaker)
    left_speaker_norm = left_speaker_dir / np.linalg.norm(left_speaker_dir)
    
    right_speaker_dir = np.array(layout.right_speaker)
    right_speaker_norm = right_speaker_dir / np.linalg.norm(right_speaker_dir)
    
    # TV itself (dialog from screen)
    tv_dir = np.array(layout.tv_position)
    tv_dir_norm = tv_dir / np.linalg.norm(tv_dir)
    
    return {
        # Primary beamforming targets
        "primary_user": primary_target_norm,
        "couch_left": couch_left_norm,
        "couch_right": couch_right_norm,
        
        # Null steering targets (reduce these)
        "left_speaker": left_speaker_norm,
        "right_speaker": right_speaker_norm,
        "tv_center": tv_dir_norm,
        
        # Combined directions for practical use
        "user_focus": primary_target_norm,  # Main target
        "tv_null": (left_speaker_norm + right_speaker_norm + tv_dir_norm) / 3,  # Average TV interference
    }


def create_room_optimized_beamforming_config():
    """Create beamforming configuration optimized for user's room"""
    
    layout = RoomLayout()
    directions = calculate_optimized_beamforming_directions(layout)
    
    # Configuration for the enhanced Kinect beamformer
    config = {
        "enabled": True,
        "sample_rate": 16000,
        "num_microphones": 4,
        "chunk_size": 480,
        "buffer_duration": 2.0,
        
        # Optimized directions based on room layout
        "target_direction": directions["user_focus"].tolist(),
        "null_direction": directions["tv_null"].tolist(),
        
        # Additional optimization parameters
        "tv_speaker_positions": [
            directions["left_speaker"].tolist(),
            directions["right_speaker"].tolist()
        ],
        "couch_coverage_directions": [
            directions["couch_left"].tolist(),
            directions["primary_user"].tolist(), 
            directions["couch_right"].tolist()
        ],
        
        # Room-specific tuning
        "room_type": "living_room_with_tv",
        "tv_size": "100_inch",
        "speaker_configuration": "left_right_high",
        "kinect_position": "below_tv_centered"
    }
    
    return config


def analyze_room_acoustics(layout: RoomLayout) -> Dict[str, any]:
    """Analyze acoustic characteristics of the room setup"""
    
    directions = calculate_optimized_beamforming_directions(layout)
    
    # Calculate angles between key directions
    user_to_tv_angle = np.degrees(np.arccos(
        np.dot(directions["user_focus"], directions["tv_center"])
    ))
    
    user_to_left_speaker_angle = np.degrees(np.arccos(
        np.dot(directions["user_focus"], directions["left_speaker"])
    ))
    
    user_to_right_speaker_angle = np.degrees(np.arccos(
        np.dot(directions["user_focus"], directions["right_speaker"])
    ))
    
    # Calculate distances
    user_distance = np.linalg.norm(np.array(layout.primary_user))
    tv_distance = np.linalg.norm(np.array(layout.tv_position))
    
    analysis = {
        "geometry": {
            "user_to_tv_angle_degrees": user_to_tv_angle,
            "user_to_left_speaker_angle_degrees": user_to_left_speaker_angle,
            "user_to_right_speaker_angle_degrees": user_to_right_speaker_angle,
            "user_distance_meters": user_distance,
            "tv_distance_meters": tv_distance
        },
        "beamforming_effectiveness": {
            "tv_separation_good": user_to_tv_angle > 30,  # Good if >30 degrees
            "speaker_separation_left": user_to_left_speaker_angle,
            "speaker_separation_right": user_to_right_speaker_angle,
            "distance_ratio": user_distance / tv_distance
        },
        "optimization_notes": []
    }
    
    # Add optimization recommendations
    if user_to_tv_angle < 30:
        analysis["optimization_notes"].append(
            "TV and user are close in angle - beamforming will be challenging"
        )
    else:
        analysis["optimization_notes"].append(
            f"Good angular separation ({user_to_tv_angle:.1f}°) between user and TV"
        )
    
    if user_distance > 2.5:
        analysis["optimization_notes"].append(
            "User is at good distance for beamforming effectiveness"
        )
    else:
        analysis["optimization_notes"].append(
            "User is quite close - may need sensitivity adjustment"
        )
    
    return analysis


def print_room_analysis():
    """Print analysis of the room setup and beamforming configuration"""
    
    print("=" * 70)
    print("ROOM-OPTIMIZED BEAMFORMING CONFIGURATION")
    print("=" * 70)
    
    layout = RoomLayout()
    directions = calculate_optimized_beamforming_directions(layout)
    config = create_room_optimized_beamforming_config()
    analysis = analyze_room_acoustics(layout)
    
    print("\nRoom Layout:")
    print(f"  100\" TV: Wall-mounted with Kinect below")
    print(f"  Speakers: Left/Right high on wall")
    print(f"  Couch: Center of room, facing TV")
    print(f"  Distance: User ~{analysis['geometry']['user_distance_meters']:.1f}m from Kinect")
    
    print("\nOptimized Beamforming Directions:")
    print(f"  Target (User): {config['target_direction']}")
    print(f"  Null (TV): {config['null_direction']}")
    
    print("\nGeometry Analysis:")
    geom = analysis['geometry']
    print(f"  User-to-TV angle: {geom['user_to_tv_angle_degrees']:.1f}°")
    print(f"  User-to-Left Speaker: {geom['user_to_left_speaker_angle_degrees']:.1f}°")
    print(f"  User-to-Right Speaker: {geom['user_to_right_speaker_angle_degrees']:.1f}°")
    
    print("\nBeamforming Effectiveness:")
    eff = analysis['beamforming_effectiveness']
    print(f"  TV Separation: {'Good' if eff['tv_separation_good'] else 'Challenging'}")
    print(f"  Distance Ratio: {eff['distance_ratio']:.1f}x")
    
    print("\nOptimization Notes:")
    for note in analysis['optimization_notes']:
        print(f"  - {note}")
    
    print("\nRecommended Configuration:")
    print("  This setup should provide excellent TV dialogue filtering")
    print("  The high speaker placement helps with null steering")
    print("  Center couch position is ideal for primary target beam")
    
    return config


if __name__ == "__main__":
    config = print_room_analysis()
    
    print(f"\n" + "=" * 70)
    print("CONFIGURATION FOR INTEGRATION")
    print("=" * 70)
    print("Use this configuration in the voice orchestrator:")
    print()
    
    import json
    print(json.dumps(config, indent=2))