#######################################################################################################################
# Plot style of the figures made in R, the same as plot_style.py: the colours are copied from there (a test in
# tests/test_plot_style.py keeps them equal), so change them in both files. Load it with
#     source(file.path(<repo>, "src", "spatio_temporal_myocardinal_changes_ct", "plot_style.R"))
# and call style_par() after opening a device for base graphics. No titles: a figure gets its caption in the report.
#######################################################################################################################

HUES <- c(
  blue = "#2d6bab",
  vermilion = "#d05f43",
  ochre = "#d3a329",
  teal = "#34a08e",
  plum = "#864a81",
  green = "#5a9147"
)
PALETTE <- unname(HUES)
BACKGROUND <- "#ffffff"
TEXT_COLOR <- "#191919"
MUTED_COLOR <- "#666666"
AXIS_COLOR <- "#bbbbbb"
GRID_COLOR <- "#eeeeee"
MISSING_COLOR <- "#c8c8c8"
NORMAL_COLOR <- HUES[["blue"]]
FLAGGED_COLOR <- HUES[["vermilion"]]
ALL_COLOR <- MUTED_COLOR
DIVERGING_COLORS <- c(
  "#193d6b", "#285990", "#3876b7", "#6495ca", "#8fb5dc", "#c2d5e9", "#f5f5f5",
  "#eacbc1", "#dca18f", "#cb7863", "#b84c37", "#923427", "#6d1c19"
)
SEQUENTIAL_COLORS <- c(
  "#f4f9fe", "#d8e7f5", "#bbd4ed", "#99bcdf", "#6c99c9", "#3e77b3", "#265992", "#1b406d", "#11284b"
)
FONT_SIZE <- 12
LABEL_SIZE <- 14
TICK_SIZE <- 12
LEGEND_SIZE <- 13

#' A lighter tint of a colour, mixed with white, for filled areas such as boxes, bars and bands.
#'
#' @param color Any R colour, e.g. a value of HUES.
#' @param amount Share of white, from 0 (the colour itself) to 1 (white).
#' @return The tint as a hex string.
light <- function(color, amount = 0.6) {
  rgb_values <- grDevices::col2rgb(color)[, 1] / 255
  tint <- rgb_values + (1 - rgb_values) * amount
  tolower(grDevices::rgb(tint[1], tint[2], tint[3]))
}

#' Graphical parameters of the style for base graphics on the open device: white background, sans-serif font in the
#' style's sizes (relative to a 12 pt base), text in TEXT_COLOR and light grey axes.
#'
#' @param ... Further graphical parameters, e.g. mfrow or mar.
#' @return The previous parameters, invisibly, as par() returns them.
style_par <- function(...) {
  graphics::par(
    bg = BACKGROUND, family = "sans", ps = FONT_SIZE, cex = 1, cex.lab = LABEL_SIZE / FONT_SIZE,
    cex.axis = TICK_SIZE / FONT_SIZE, col = TEXT_COLOR, col.lab = TEXT_COLOR, col.axis = TEXT_COLOR,
    fg = AXIS_COLOR, las = 1, mgp = c(2.6, 0.6, 0), tcl = -0.3, bty = "l", ...
  )
}
