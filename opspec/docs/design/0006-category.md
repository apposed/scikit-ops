# 0006 — An op's category

## Background

GUIs that list ops (napari-skopkit, Tim Monko's ndev-workflows) want to group
them, so currently we require a manually generated list. Tim asked for this in
apposed/napari-skopkit#3.

## Decision

`@op(category=Category.segment)`, where `Category` is an Enum in opspec:

    filter, transform, measure, register, project, segment, track, classify,
    annotate, detect, train, generate

The first nine are napari's Layers menu groups; the last three are some op
categories that napari does not have.

A string that matches one of these (e.g. `"segment"`) could work too.

It is up to the calling code to determine what to do with the 'category'. The
enum is provided as a convenience to make it easy to ensure the category
matches a 'blessed' category name. However the category could be any string,
and the caller determines how to handle it.
