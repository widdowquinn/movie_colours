#! /usr/bin/env python
# -*- coding: utf-8 -*-
#
# (c) Leighton Pritchard 2022
# Author: Leighton Pritchard
#
# The MIT License
#
# Copyright (c) 2022 Leighton Pritchard
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""A script to convert a movie file into a representative colour image"""

import logging
import logging.config
import re
import sys

from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
from itertools import chain
from pathlib import Path

import cv2
import numpy as np

from tqdm import tqdm


def build_parser():
    """Return ArgumentParser for CLI"""
    parser = ArgumentParser(
        prog="movie_colours", formatter_class=ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "-i",
        "--inpath",
        action="store",
        dest="inpath",
        default=None,
        type=Path,
        help="path to input movie file",
        required=True,
    )
    parser.add_argument(
        "-o",
        "--outpath",
        action="store",
        dest="outpath",
        default=None,
        type=Path,
        help="path to output image file",
        required=True,
    )    
    parser.add_argument(
        "--height",
        action="store",
        dest="imheight",
        default=600,
        type=int,
        help="output image height (px)",
    )
    parser.add_argument(
        "--width",
        action="store",
        dest="imwidth",
        default=1410,
        type=int,
        help="output image width (px)",
    )
    parser.add_argument(
        "-l",
        "--logfile",
        dest="logfile",
        action="store",
        default=None,
        type=Path,
        help="logfile location",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        dest="verbose",
        default=False,
        help="report verbose progress to log",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        dest="debug",
        default=False,
        help="report debug messages to log",
    )    

    return parser

def parse_cmdline(argv = None):
    """Return Namespace parsed from commmand-line options.

    :param argv:  List of command-line options
                  (used for testing)

    This function expects the argv argument to be empty, when run from the
    command-line.
    """
    # Process supplied arguments
    if argv is None:  # Use command-line
        argv = sys.argv[1:]
    parser = build_parser()

    return parser.parse_args([str(_) for _ in argv])

def movie_to_frame_colours(moviepath):
    """Return generator of cv2.VideoCapture frame average colours"""
    video = cv2.VideoCapture(str(moviepath))

    success = True
    while success:
        success, frame = video.read()
        if success:
            # yield average colour of frame
            yield np.uint(np.average(np.average(frame, axis=0), axis=0))  
    
def movie_to_colour_bins(moviepath, imwidth):
    """Return average colour for each bin in the movie
    
    The movie will usually be too long to have one pixel width per
    frame, so we need to bin frames into a useful size. We calculate
    this size as binwidth = (movie_frames / imwidth).
    """
    logger = logging.getLogger(__name__)

    # Parse movie file into a list of frame colours
    logger.info("Reading movie from %s as average frame colours", moviepath)
    frame_colours = []
    movie_frames = tqdm(movie_to_frame_colours(moviepath))
    movie_frames.set_description("Reading movie frames")
    for frame_colour in movie_frames:
        frame_colours.append(frame_colour)

    # Bin frames to the required image width
    logger.info("Binning frames to %d pixels wide", imwidth)
    bins = []
    if len(frame_colours) > imwidth:
        binwidth = int(np.floor(len(frame_colours) / imwidth))
        frame_steps = tqdm(range(0, len(frame_colours), binwidth))
        frame_steps.set_description("Binning frames")
        for idx in frame_steps:
            bins.append(frame_colours[idx:idx + binwidth])
    else:
        binwidth = int(np.ceil(imwidth / len(frame_colours)))

        for frame_colour in tqdm(frame_colours):
            bins.append([frame_colour] * binwidth)

        # There's no need to calculate an average, so just return
        # the current list (truncated to the image width)
        if len(bins) > imwidth:
            logger.warning(termcolor("Truncating %d bins to %d", "MAGENTA"), len(bins), imwidth)
        return np.array(list((chain(*bins)))[:imwidth])
    
    bin_colours = []
    for bin in bins:
        bin_colours.append(np.average(bin, axis=0))

    # Return binned average colours
    if len(bin_colours) > imwidth:
        logger.warning(termcolor("Truncating %d bins to %d", "MAGENTA"), len(bin_colours), imwidth)    
    return np.array(bin_colours[:imwidth], dtype=np.uint)

def colours_to_image(bin_colours, imheight, imwidth):
    """Return image from bin colours"""
    logger = logging.getLogger(__name__)

    logger.info("Creating image data from bin colours")
    n, d = bin_colours.shape
    img = np.repeat(bin_colours, imheight, axis=0)
    img = np.reshape(img, (n, imheight, d)).transpose(1,0,2)

    return img

class NoColorFormatter(logging.Formatter):

    """Log formatter that strips terminal colour escape codes from the log message."""

    ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

    def format(self, record):
        """Return logger message with terminal escapes removed."""
        return "[%s] [%s]: %s" % (
            record.levelname,
            record.name,
            re.sub(self.ANSI_RE, "", record.msg % record.args),
        )

def termcolor(
    logstr, color = None, bold = False
):
    """Return the passed logstr, wrapped in terminal colouring."""
    # For terminal colouring
    termcolors = {
        "BLACK": 0,
        "RED": 1,
        "GREEN": 2,
        "YELLOW": 3,
        "BLUE": 4,
        "MAGENTA": 5,
        "CYAN": 6,
        "WHITE": 7,
    }
    reset = "\033[0m"

    # Colour the string
    if isinstance(color, str) and color.upper() in termcolors:
        logstr = f"\033[1;{30 + termcolors[color.upper()]}m{logstr}{reset}"

    # Make the string bold
    if bold is True:
        logstr = f"\033[1m{logstr}"
        if not logstr.endswith(reset):
            logstr += reset

    return logstr

def config_logger(args = None):
    """Configure script-level logging.

    :param args: CLI namespace; logfile is used to create a logfile,
        verbose and debug control logging level.
    """
    # Default logger for this module
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)

    # Create and add STDERR handler
    errformatter = logging.Formatter("[%(levelname)s] [%(name)s]: %(message)s")
    errhandler = logging.StreamHandler(sys.stderr)
    if args is not None and args.verbose:
        errhandler.setLevel(logging.INFO)
    elif args is not None and args.debug:
        errhandler.setLevel(logging.DEBUG)
    else:
        errhandler.setLevel(logging.WARNING)
    errhandler.setFormatter(errformatter)
    logger.addHandler(errhandler)

    # If args.logfile is provided, add a FileHandler for logfile
    if args is not None and args.logfile is not None:
        logdir = args.logfile.parents[0]
        # Check that output directory exists and, if not, create it
        try:
            if not logdir == Path.cwd():
                logdir.mkdir(exist_ok=True)
        except OSError:
            logger.error(
                "Could not create log directory %s (exiting)", logdir, exc_info=True
            )
            raise SystemExit(1)

        # Create logfile handler
        logformatter = NoColorFormatter()
        loghandler = logging.FileHandler(args.logfile, mode="w", encoding="utf8")
        if args.debug:
            loghandler.setLevel(logging.DEBUG)
        else:
            loghandler.setLevel(logging.INFO)
        loghandler.setFormatter(logformatter)
        logger.addHandler(loghandler)

def main():
    """Convert movie to image of average colours"""
    args = parse_cmdline()
    config_logger(args)
    logger = logging.getLogger(__name__)

    if args.outpath.exists():
        logger.error(termcolor("Output path %s already exists (exiting)", "RED"), args.outpath)
        sys.exit(1)

    if not args.inpath.exists():
        logger.error(termcolor("Input path %s does not exist (exiting)", "RED"), args.inpath)
        sys.exit(1)

    # Generate image
    bin_colours = movie_to_colour_bins(args.inpath, args.imwidth)
    img = colours_to_image(bin_colours, args.imheight, args.imwidth)
    cv2.imwrite(str(args.outpath), img)

if __name__ == "__main__":
    main()
    