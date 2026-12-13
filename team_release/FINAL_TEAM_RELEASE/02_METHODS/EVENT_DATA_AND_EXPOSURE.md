# Event catalog and exposure

The input is a curated 569-record NYC event catalog. It includes 521 sports, 28 conventions, 12 festivals, six other events and two parades. The geography is represented as 549 point records, 14 routes and six areas. The primary model uses eligible point venues with usable coordinates and schedules. Route and area footprints are unknown at grid resolution and excluded by the established policy.

For a point event, mark a cell if its center is within 1.0 km spherical distance of the anchor or its aligned bounds contain the anchor. A target hour counts if the hour midpoint falls in the half-open window from scheduled start minus two hours to expected end plus three hours. The catalog entry must satisfy heuristic `known_by ≤ target hour start`. Overlaps form a union, so multiple events can flag the same target once. Event count, nearest distance, time relative to start and expected end, category flags and phase flags can still retain aspects of overlaps. Unverified end and strict schedule flags describe confidence in metadata.

A neighborhood-scale radius and an asymmetric schedule window allow for activity near a venue before start and after dispersal. They are inherited design assumptions held fixed for this comparison. The experiment has no empirical claim that these thresholds are optimal. Forecasts use schedule fields and expected end conventions, with exact historical availability unverified. Under strict dated field-level availability the catalog has zero eligible exposures. Neither attendance nor realized event results are predictors.

![Example spatial and temporal mask](../04_FIGURES/mask_geometry_and_timeline.png)
