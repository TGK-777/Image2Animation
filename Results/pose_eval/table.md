## amateur (1176 images)

| model | PCK@0.05 | PCK@0.1 | PCK@0.2 | face | shoulders_hips | elbows_wrists | knees_ankles |
|---|---|---|---|---|---|---|---|
| rtmpose-m zero-shot | 0.208 | 0.365 | 0.565 | 0.468 | 0.333 | 0.352 | 0.281 |
| vitpose-b zero-shot | 0.302 | 0.470 | 0.644 | 0.656 | 0.399 | 0.427 | 0.352 |
| synthetic A | 0.300 | 0.553 | 0.808 | 0.644 | 0.536 | 0.406 | 0.603 |
| synthetic B | 0.334 | 0.570 | 0.807 | 0.735 | 0.533 | 0.493 | 0.479 |
| synthetic A+B | 0.320 | 0.563 | 0.809 | 0.671 | 0.520 | 0.441 | 0.594 |
| real drawings | 0.883 | 0.942 | 0.973 | 0.952 | 0.943 | 0.921 | 0.949 |
| real + synthetic | 0.880 | 0.942 | 0.973 | 0.950 | 0.944 | 0.919 | 0.951 |

Differences in percentage points, with the 95% range over resampled test images:

| difference | PCK@0.05 | PCK@0.1 | PCK@0.2 |
|---|---|---|---|
| synthetic A minus vitpose-b zero-shot | -0.1 (-1.3 to +1.0) | +8.3 (+6.8 to +9.8) | +16.4 (+14.9 to +17.9) |
| synthetic B minus vitpose-b zero-shot | +3.2 (+2.1 to +4.4) | +10.0 (+8.6 to +11.5) | +16.3 (+14.9 to +17.7) |
| synthetic B minus synthetic A | +3.3 (+2.5 to +4.2) | +1.7 (+0.8 to +2.6) | -0.0 (-0.8 to +0.7) |
| synthetic A+B minus synthetic B | -1.4 (-2.1 to -0.7) | -0.7 (-1.5 to +0.1) | +0.2 (-0.5 to +0.9) |
| real + synthetic minus real drawings | -0.3 (-0.6 to +0.0) | -0.0 (-0.3 to +0.2) | +0.0 (-0.1 to +0.2) |

## synthetic_A (157 images)

| model | PCK@0.05 | PCK@0.1 | PCK@0.2 | face | shoulders_hips | elbows_wrists | knees_ankles |
|---|---|---|---|---|---|---|---|
| rtmpose-m zero-shot | 0.637 | 0.786 | 0.879 | 0.873 | 0.866 | 0.736 | 0.646 |
| vitpose-b zero-shot | 0.647 | 0.792 | 0.884 | 0.918 | 0.849 | 0.728 | 0.643 |
| synthetic A | 0.931 | 0.974 | 0.992 | 1.000 | 0.997 | 0.933 | 0.960 |
| synthetic B | 0.873 | 0.954 | 0.986 | 0.999 | 0.981 | 0.917 | 0.908 |
| synthetic A+B | 0.924 | 0.975 | 0.993 | 1.000 | 0.995 | 0.947 | 0.951 |
| real drawings | 0.599 | 0.798 | 0.945 | 0.903 | 0.768 | 0.811 | 0.686 |
| real + synthetic | 0.890 | 0.963 | 0.985 | 0.996 | 0.997 | 0.924 | 0.928 |

Differences in percentage points, with the 95% range over resampled test images:

| difference | PCK@0.05 | PCK@0.1 | PCK@0.2 |
|---|---|---|---|
| synthetic A minus vitpose-b zero-shot | +28.4 (+24.5 to +32.4) | +18.2 (+14.3 to +22.4) | +10.8 (+7.8 to +14.2) |
| synthetic B minus vitpose-b zero-shot | +22.6 (+19.2 to +26.2) | +16.1 (+12.7 to +20.1) | +10.2 (+7.4 to +13.4) |
| synthetic B minus synthetic A | -5.8 (-8.3 to -3.6) | -2.0 (-3.6 to -0.6) | -0.6 (-1.6 to +0.2) |
| synthetic A+B minus synthetic B | +5.1 (+3.1 to +7.3) | +2.1 (+0.8 to +3.5) | +0.7 (+0.0 to +1.5) |
| real + synthetic minus real drawings | +29.1 (+26.1 to +32.5) | +16.5 (+13.7 to +19.4) | +4.0 (+2.7 to +5.4) |

## synthetic_B (147 images)

| model | PCK@0.05 | PCK@0.1 | PCK@0.2 | face | shoulders_hips | elbows_wrists | knees_ankles |
|---|---|---|---|---|---|---|---|
| rtmpose-m zero-shot | 0.843 | 0.928 | 0.969 | 0.931 | 0.997 | 0.920 | 0.862 |
| vitpose-b zero-shot | 0.849 | 0.932 | 0.972 | 0.980 | 0.978 | 0.929 | 0.830 |
| synthetic A | 0.966 | 0.987 | 0.995 | 1.000 | 1.000 | 0.980 | 0.966 |
| synthetic B | 0.976 | 0.992 | 0.997 | 1.000 | 1.000 | 0.988 | 0.978 |
| synthetic A+B | 0.976 | 0.991 | 0.997 | 1.000 | 1.000 | 0.990 | 0.973 |
| real drawings | 0.735 | 0.882 | 0.959 | 0.956 | 0.884 | 0.871 | 0.796 |
| real + synthetic | 0.960 | 0.980 | 0.990 | 1.000 | 1.000 | 0.971 | 0.942 |

Differences in percentage points, with the 95% range over resampled test images:

| difference | PCK@0.05 | PCK@0.1 | PCK@0.2 |
|---|---|---|---|
| synthetic A minus vitpose-b zero-shot | +11.6 (+9.4 to +14.0) | +5.5 (+4.0 to +7.2) | +2.3 (+1.4 to +3.3) |
| synthetic B minus vitpose-b zero-shot | +12.7 (+10.2 to +15.2) | +6.0 (+4.2 to +7.9) | +2.5 (+1.6 to +3.6) |
| synthetic B minus synthetic A | +1.0 (+0.2 to +1.9) | +0.5 (+0.0 to +1.1) | +0.2 (-0.0 to +0.6) |
| synthetic A+B minus synthetic B | -0.0 (-0.6 to +0.4) | -0.1 (-0.5 to +0.2) | -0.0 (-0.3 to +0.1) |
| real + synthetic minus real drawings | +22.4 (+19.4 to +25.6) | +9.8 (+7.6 to +12.0) | +3.1 (+2.0 to +4.4) |
