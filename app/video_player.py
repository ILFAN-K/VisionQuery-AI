import os
import hashlib
from datetime import timedelta

import streamlit as st


def get_video_path(url):
    """
    Generate the path to the video file based on the URL.

    Args:
        url (str): The YouTube URL of the video.

    Returns:
        str: The path to the video file.
    """
    video_hash = hashlib.md5(url.encode("utf-8")).hexdigest()
    return os.path.join("data", "raw_video", f"{video_hash}.mp4")


def format_time(seconds):
    """Format seconds as HH:MM:SS."""
    return str(timedelta(seconds=int(seconds)))


def display_video(url, start_time=0):
    """
    Display a video in the Streamlit UI with an optional starting timestamp.

    Args:
        url (str): The YouTube URL of the video.
        start_time (float, optional): The time in seconds where the video should start.

    Returns:
        bool: True if the video was displayed successfully, False otherwise.
    """
    video_path = get_video_path(url)

    if not os.path.exists(video_path):
        st.error(f"Video file not found at {video_path}")
        return False

    abs_video_path = os.path.abspath(video_path)
    st.write(f"Video timestamp: {format_time(start_time)}")
    st.video(abs_video_path, start_time=int(start_time))
    st.info(f"Video will play from {format_time(start_time)} to {format_time(start_time + 20)}")
    return True


def display_video_segment(url, start_time, end_time=None, show_keyframe=False):
    """
    Display a specific segment of a video.

    Args:
        url (str): The YouTube URL of the video.
        start_time (float): The start time of the segment in seconds.
        end_time (float, optional): The end time of the segment in seconds.
        show_keyframe (bool, optional): Reserved flag for keyframe display.

    Returns:
        bool: True if the segment was displayed successfully, False otherwise.
    """
    if end_time is None:
        end_time = start_time + 20

    duration = end_time - start_time
    video_path = get_video_path(url)

    if not os.path.exists(video_path):
        st.error(f"Video file not found at {video_path}")
        return False

    abs_video_path = os.path.abspath(video_path)
    st.write(f"Video segment: {format_time(start_time)} to {format_time(end_time)} (Duration: {format_time(duration)})")
    st.video(abs_video_path, start_time=int(start_time))
    return True


def create_timestamp_link(seconds, label=None):
    """
    Format a timestamp label for display.
    """
    if label is None:
        label = format_time(seconds)
    return f"[{label}]"
