# Report figure case selection

The report uses two real-image cases so intermediate figures do not overfit to a single visual condition.

## Good metric case

- Image: `data\splits\test\images\potholes249.png`
- Annotation: `data\splits\test\annotations\potholes249.json`
- Reason: test IoU=0.5: TP=1, FP=0, FN=0, F1=1.000, mean IoU=0.923

## Hard noisy case

- Image: `data\sample\images\potholes457.png`
- Annotation: `data\sample\annotations\potholes457.json`
- Reason: many small potholes, wet/dark texture, strong background noise; useful for failure analysis
