from html import escape

COLORS = ("#426688", "#dc622f", "#27857d")
LEFT, TOP, WIDTH, HEIGHT = 105, 95, 780, 340


def label(x, y, value, size=18, anchor="middle"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">'
            f'{escape(str(value))}</text>')


def write(path, pieces):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="940" height="520" '
                    'viewBox="0 0 940 520" font-family="Arial, sans-serif" fill="#162740">'
                    '<rect width="940" height="520" fill="#fff"/>'
                    + "".join(pieces) + "</svg>", encoding="utf-8")


def line_chart(path, title, xlabel, ylabel, series, scatter_last=False):
    all_points = [point for _, points in series for point in points]
    min_x, max_x = min(x for x,_ in all_points), max(x for x,_ in all_points)
    min_y, max_y = min(y for _,y in all_points), max(y for _,y in all_points)
    pad = 0.06 * (max_y - min_y or 1)
    min_y -= pad
    max_y += pad
    pieces = [label(LEFT, 39, title, 25, "start"), label(495, 499, xlabel),
              f'<g transform="translate(26 265) rotate(-90)">{label(0, 0, ylabel)}</g>']

    def xcoord(x):
        return LEFT + WIDTH * (x - min_x) / (max_x - min_x or 1)

    def ycoord(y):
        return TOP + HEIGHT * (max_y - y) / (max_y - min_y)

    for i in range(6):
        fraction = i / 5
        x = LEFT + WIDTH * fraction
        y = TOP + HEIGHT * (1-fraction)
        pieces.extend((f'<path d="M{LEFT} {y} h{WIDTH}" stroke="#dedfe4"/>',
                       label(LEFT-10, y+5, f"{min_y+(max_y-min_y)*fraction:.4g}", 15, "end"),
                       label(x, TOP+HEIGHT+23, f"{min_x+(max_x-min_x)*fraction:.6g}", 15)))
    for i, (name, points) in enumerate(series):
        color = COLORS[i % len(COLORS)]
        legend_x = LEFT + i * 220
        pieces.extend((f'<circle cx="{legend_x+5}" cy="68" r="5" fill="{color}"/>',
                       label(legend_x+19, 74, name, 16, "start")))
        if scatter_last and i == len(series) - 1:
            pieces.extend(f'<circle cx="{xcoord(x):.2f}" cy="{ycoord(y):.2f}" r="5" fill="{color}"/>'
                          for x,y in points)
        else:
            coordinates = " ".join(f"{xcoord(x):.2f},{ycoord(y):.2f}" for x,y in points)
            pieces.append(f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="2.4"/>')
    write(path, pieces)


def heatmap(path, grid, scores, chosen):
    temperatures, sigmas = (sorted(set(col)) for col in zip(*grid))
    low, high = min(scores), max(scores)
    pieces = [label(90, 42, "Median final MSE across three seeds", 25, "start"),
              label(480, 491, "Proposal sigma"), label(112, 90, "Temperature", 16)]
    for column, value in enumerate(sigmas):
        pieces.append(label(250 + 124*column, 450, value))
    for i, ((temperature, sigma), score) in enumerate(zip(grid, scores)):
        row, column = temperatures.index(temperature), sigmas.index(sigma)
        x, y = 190 + 124*column, 110 + 62*row
        if column == 0:
            pieces.append(label(147, y+34, temperature))
        light = 89 - 24*(score-low)/(high-low or 1)
        border = '#dc622f' if i == chosen else '#ffffff'
        pieces.append(f'<rect x="{x}" y="{y}" width="120" height="58" fill="hsl(205 50% {light}%)" '
                      f'stroke="{border}" stroke-width="3"/>')
        pieces.append(label(x+60, y+35, f"{score:.1f}"))
    write(path, pieces)
