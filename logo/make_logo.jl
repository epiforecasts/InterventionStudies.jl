#!/usr/bin/env julia
# Generate the InterventionStudies.jl hex sticker, in the style of the
# EpiBranch.jl sticker: the same frame, palettes and type.
#
# Run from the logo/ directory:
#   julia --project=. make_logo.jl
#
# Writes:
#   logo.svg, logo.png             dark sticker
#   logo-light.svg, logo-light.png light sticker
#   ../docs/src/assets/logo-dark.svg  dark sticker
#   ../docs/src/assets/logo.svg       light sticker
# The SVG pair follows Documenter's convention (logo.svg in light mode,
# logo-dark.svg in dark mode). The README embeds logo-dark.svg.
#
# The picture is a randomised trial: one population split into two arms,
# with more infections in the control arm (left) than in the intervention
# arm (right).

using Luxor

const JULIA_RED = "#CB3C33"
const JULIA_GREEN = "#389826"
const JULIA_PURPLE = "#9558B2"

const DARK = (
    ground = "#1A1A2E",
    rim = "#E8E8F0",
    edge = "#9DA3B4",
    root = "#FFFFFF",
    susceptible = "#5A6078",
)

# The root is navy so it stays the most prominent node on a pale ground.
const LIGHT = (
    ground = "#F7F7FB",
    rim = "#1A1A2E",
    edge = "#7C8296",
    root = "#1A1A2E",
    susceptible = "#C9CCD8",
)

const HEX_WIDTH = 1200
const HEX_HEIGHT = round(Int, HEX_WIDTH * 2 / sqrt(3))
const HEX_RADIUS = HEX_HEIGHT / 2

# Each arm is a 4 × 4 block of people; the listed positions (row, column)
# are infected.
const CONTROL_INFECTED = [
    (1, 2), (1, 3), (2, 1), (2, 2), (2, 4), (3, 2), (3, 3), (4, 1), (4, 3),
]
const INTERVENTION_INFECTED = [(2, 3), (3, 1), (4, 4)]

function draw_hex_frame(radius, palette; border_width = 20)
    vertices = [
        Point(radius * cos(π / 2 + i * π / 3), -radius * sin(π / 2 + i * π / 3))
            for i in 0:5
    ]
    sethue(palette.ground)
    poly(vertices, :fill, close = true)
    sethue(palette.rim)
    setline(border_width)
    return poly(vertices, :stroke, close = true)
end

function node(p, r, colour, palette)
    sethue(colour)
    circle(p, r, :fill)
    sethue(palette.ground)
    setline(2.5)
    return circle(p, r, :stroke)
end

function draw_arm(centre_x, infected, colour, palette; top = -175, step = 82, r = 26)
    xs = centre_x .+ step .* ((1:4) .- 2.5)
    ys = top .+ step .* ((1:4) .- 1)
    pad = 52
    setline(7)
    sethue(colour)
    width = xs[end] - xs[1] + 2pad
    height = ys[end] - ys[1] + 2pad
    box(Point(centre_x, (ys[1] + ys[end]) / 2), width, height, 34, :stroke)
    for (i, y) in enumerate(ys), (j, x) in enumerate(xs)
        colour_ij = (i, j) in infected ? JULIA_RED : palette.susceptible
        node(Point(x, y), r, colour_ij, palette)
    end
    return Point(centre_x, ys[1] - pad)
end

function draw_trial(palette)
    arm_x = 230
    root = Point(0, -440)
    control_top = draw_arm(-arm_x, CONTROL_INFECTED, JULIA_PURPLE, palette)
    intervention_top = draw_arm(arm_x, INTERVENTION_INFECTED, JULIA_GREEN, palette)
    setline(6)
    setlinecap("round")
    sethue(palette.edge)
    line(root, control_top, :stroke)
    line(root, intervention_top, :stroke)
    node(control_top, 24, JULIA_PURPLE, palette)
    node(intervention_top, 24, JULIA_GREEN, palette)
    return node(root, 34, palette.root, palette)
end

function draw_title(radius, palette; text = "InterventionStudies.jl", font_size = 84)
    sethue(palette.rim)
    setfont("Liberation Sans Bold", font_size)
    return settext(text, Point(0, radius * 0.52); halign = "center", valign = "center")
end

function build_logo(path_svg, path_png; palette = DARK)
    for (path, format) in ((path_svg, :svg), (path_png, :png))
        Drawing(HEX_WIDTH, HEX_HEIGHT, path)
        origin()
        background(1, 1, 1, 0)
        draw_hex_frame(HEX_RADIUS - 12, palette)
        draw_trial(palette)
        draw_title(HEX_RADIUS, palette)
        finish()
    end
    return
end

if abspath(PROGRAM_FILE) == @__FILE__
    build_logo("logo.svg", "logo.png"; palette = DARK)
    build_logo("logo-light.svg", "logo-light.png"; palette = LIGHT)
    assets = joinpath(@__DIR__, "..", "docs", "src", "assets")
    mkpath(assets)
    cp("logo.svg", joinpath(assets, "logo-dark.svg"); force = true)
    cp("logo-light.svg", joinpath(assets, "logo.svg"); force = true)
end
