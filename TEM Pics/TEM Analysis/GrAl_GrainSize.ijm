// =====================================================================
//  GrAl dark-field TEM grain-size analysis
//  Fiji / ImageJ 1.x macro  (.ijm)
//
//  For each TIFF in a folder it produces:
//    <name>_processed.tif/.png   background-subtracted, smoothed image
//    <name>_mask.tif/.png        binary segmentation mask
//    <name>_outlines.tif/.png    numbered particle outlines
//    <name>_overlay.png          detected grains drawn on the original image
//    <name>_ROIs.zip             the grain ROIs (re-openable in the ROI Manager)
//    <name>_grains.csv           per-grain: area, Feret, circularity, ECD ...
//    <name>_histogram.png        ECD distribution
//  and, in the output folder:
//    ALL_grains.csv              every grain from every image, pooled
//    SUMMARY.csv                 one row per image (n, mean ECD, D10/50/90 ...)
//
//  Sizes are reported in NANOMETRES. The macro reads the scale stored in
//  the TIFF; if an image is uncalibrated it asks you for nm/pixel.
// =====================================================================

// ---- optional: hard-code your folder here, or leave "" to be asked ----
inputDir = "";     // e.g. "C:\\Users\\kleva\\OneDrive\\Desktop\\TEM Pics\\"
// ----------------------------------------------------------------------

requires("1.52t");

if (inputDir == "")
    inputDir = getDirectory("Choose the folder containing your TEM TIFF images");
if (!endsWith(inputDir, File.separator))
    inputDir = inputDir + File.separator;

// ---------------------------- parameters ------------------------------
methods = newArray("Otsu", "Triangle", "Li", "Moments", "MaxEntropy", "Yen",
                   "Huang", "IsoData", "Mean", "Percentile", "RenyiEntropy",
                   "MinError", "Minimum", "Intermodes", "Default", "Manual");

Dialog.create("GrAl grain-size analysis");
Dialog.addMessage("Pre-processing (all distances in nanometres)");
Dialog.addNumber("Rolling-ball background radius (nm):", 3.0);
Dialog.addNumber("Gaussian blur sigma (nm):", 0.5);
Dialog.addChoice("Auto-threshold method:", methods, "Otsu");
Dialog.addNumber("   Manual threshold (0-255, only if 'Manual'):", 40);
Dialog.addMessage("Segmentation");
Dialog.addCheckbox("Fill holes", true);
Dialog.addCheckbox("Despeckle mask (binary open)", true);
Dialog.addCheckbox("Watershed (split touching grains)", true);
Dialog.addMessage("Particle selection");
Dialog.addNumber("Minimum grain area (nm^2):", 1.0);
Dialog.addNumber("Maximum grain area (nm^2, 0 = no limit):", 0);
Dialog.addNumber("Minimum circularity (0-1):", 0.00);
Dialog.addCheckbox("Exclude grains touching the image edge", false);
Dialog.addMessage("Cropping");
Dialog.addNumber("Crop from bottom, e.g. info bar (pixels):", 0);
Dialog.addCheckbox("Let me draw a crop rectangle on each image", false);
Dialog.addMessage("Output");
Dialog.addNumber("Histogram bin width (nm):", 0.5);
Dialog.addNumber("Histogram font size (pt):", 26);
Dialog.addNumber("Histogram resolution factor (1 = off):", 3);
Dialog.addCheckbox("Save ECD histogram per image", true);
Dialog.addString("Output sub-folder name:", "GrainAnalysis");
Dialog.show();

rollNm      = Dialog.getNumber();
sigmaNm     = Dialog.getNumber();
thrMethod   = Dialog.getChoice();
manualThr   = Dialog.getNumber();
doFill      = Dialog.getCheckbox();
doOpen      = Dialog.getCheckbox();
doWatershed = Dialog.getCheckbox();
minArea     = Dialog.getNumber();
maxArea     = Dialog.getNumber();
minCirc     = Dialog.getNumber();
doExclude   = Dialog.getCheckbox();
cropBottom  = Dialog.getNumber();
doCrop      = Dialog.getCheckbox();
binW        = Dialog.getNumber();
histFont    = Dialog.getNumber();
histScale   = Dialog.getNumber();
doHist      = Dialog.getCheckbox();
outName     = Dialog.getString();

if (binW <= 0) binW = 0.5;
if (histFont < 6) histFont = 6;
if (histScale < 1) histScale = 1;
maxAreaStr = "Infinity";
if (maxArea > 0) maxAreaStr = d2s(maxArea, 6);

outDir = inputDir + outName + File.separator;
File.makeDirectory(outDir);
if (!File.exists(outDir))
    exit("Could not create the output folder:\n" + outDir);

// ---------------------------- file list -------------------------------
list  = getFileList(inputDir);
files = newArray(0);
for (i = 0; i < list.length; i++) {
    lo = toLowerCase(list[i]);
    if (endsWith(lo, ".tif") || endsWith(lo, ".tiff"))
        files = Array.concat(files, list[i]);
}
if (files.length == 0)
    exit("No .tif / .tiff images found in:\n" + inputDir);

// ---------------------------- housekeeping ----------------------------
close("*");
run("Clear Results");
if (isOpen("Log")) { selectWindow("Log"); run("Close"); }
run("Options...", "iterations=1 count=1 black");
setOption("BlackBackground", true);
run("Colors...", "foreground=white background=black selection=yellow");
run("Set Measurements...",
    "area mean standard modal min centroid perimeter bounding fit shape feret's integrated median display redirect=None decimal=4");

setBatchMode(!doCrop);

csvHeader = "Sample,Grain,Area_nm2,ECD_nm,Feret_nm,MinFeret_nm,Perim_nm,Circ,AR,Round,Solidity,FeretAngle_deg,X_nm,Y_nm\n";
allCsv = csvHeader;
sumCsv = "Sample,PixelSize_nm,Width_nm,Height_nm,AnalysedArea_nm2,MaskCoverage_pct,"
       + "N_grains,ECDmean_nm,ECDsd_nm,ECDmedian_nm,ECD_D10_nm,ECD_D90_nm,ECDmin_nm,ECDmax_nm,"
       + "AreaWeightedECD_nm,Feret_mean_nm,MinFeret_mean_nm,Circ_mean,AR_mean,GrainAreaFraction_pct\n";

print("\\Clear");
print("GrAl grain-size analysis  -  " + files.length + " image(s)");
print("Folder : " + inputDir);
print("Method : rolling-ball " + rollNm + " nm, sigma " + sigmaNm + " nm, "
      + thrMethod + " threshold, watershed=" + doWatershed);
print("--------------------------------------------------------------");

// ============================ main loop ===============================
for (f = 0; f < files.length; f++) {

    run("Clear Results");
    close("*");

    open(inputDir + files[f]);
    orig = getTitle();
    base = stripExt(files[f]);
    base = safeName(base);

    // -- make sure we have a single-channel 8-bit image ------------------
    if (bitDepth() == 24) run("8-bit");
    if (bitDepth() != 8) { resetMinAndMax(); run("8-bit"); }

    // -- cropping --------------------------------------------------------
    if (cropBottom > 0) {
        getDimensions(w, h, ch, sl, fr);
        if (cropBottom < h) { makeRectangle(0, 0, w, h - cropBottom); run("Crop"); }
    }
    if (doCrop) {
        selectWindow(orig);
        setTool("rectangle");
        waitForUser("Crop  -  " + files[f],
            "Draw a rectangle over the region to analyse, then press OK.\n \n"
          + "Press OK without drawing anything to use the whole image.");
        if (selectionType() == 0) run("Crop");
        run("Select None");
    }

    // -- calibration -----------------------------------------------------
    getPixelSize(unit, pw, ph);
    nmPerPx = toNm(unit, pw);
    if (nmPerPx <= 0) {
        Dialog.create("Scale needed");
        Dialog.addMessage("'" + files[f] + "' has no usable spatial calibration.");
        Dialog.addNumber("Pixel size (nm per pixel):", 0.1, 6, 10, "nm");
        Dialog.show();
        nmPerPx = Dialog.getNumber();
    }
    // d2s() is essential: plain number->string in run() options keeps only 4 decimals
    run("Set Scale...", "distance=1 known=" + d2s(nmPerPx, 10) + " unit=nm");
    getDimensions(w, h, ch, sl, fr);
    fovW = w * nmPerPx;
    fovH = h * nmPerPx;

    rollPx  = maxOf(1, round(rollNm  / nmPerPx));
    sigmaPx = sigmaNm / nmPerPx;

    // -- pre-processing --------------------------------------------------
    procTitle = base + "_processed";
    selectWindow(orig);
    run("Duplicate...", "title=[" + procTitle + "]");
    selectWindow(procTitle);
    run("Subtract Background...", "rolling=" + rollPx);
    if (sigmaPx > 0) run("Gaussian Blur...", "sigma=" + d2s(sigmaPx, 6));

    // -- thresholding ----------------------------------------------------
    maskTitle = base + "_mask";
    run("Duplicate...", "title=[" + maskTitle + "]");
    selectWindow(maskTitle);
    if (thrMethod == "Manual") setThreshold(manualThr, 255);
    else                       setAutoThreshold(thrMethod + " dark");
    setOption("BlackBackground", true);
    run("Convert to Mask");
    if (doFill) run("Fill Holes");
    // erode+dilate == binary "Open", but with command names that cannot be
    // confused with File > Open
    if (doOpen) { run("Erode"); run("Dilate"); }
    if (doWatershed) run("Watershed");

    run("Select None");
    getStatistics(statArea, statMean);
    coverage = statMean / 255 * 100;

    // -- particle analysis ------------------------------------------------
    opts = "size=" + d2s(minArea, 6) + "-" + maxAreaStr
         + " circularity=" + d2s(minCirc, 3) + "-1.000"
         + " show=Outlines display clear add";
    if (doExclude) opts = opts + " exclude";
    roiManager("reset");
    selectWindow(maskTitle);
    run("Analyze Particles...", opts);

    n = nResults;

    // -- per-grain numbers -------------------------------------------------
    ecd = newArray(n); fer = newArray(n); mfer = newArray(n);
    cir = newArray(n); ar  = newArray(n); ars = newArray(n);
    sumA = 0; sumA2 = 0;
    perCsv = csvHeader;

    for (i = 0; i < n; i++) {
        a  = getResult("Area", i);
        e  = 2 * sqrt(a / PI);
        ecd[i]  = e;
        ars[i]  = a;
        fer[i]  = getResult("Feret", i);
        mfer[i] = getResult("MinFeret", i);
        cir[i]  = getResult("Circ.", i);
        ar[i]   = getResult("AR", i);
        sumA  += a;
        sumA2 += a * e;

        setResult("Sample",  i, base);
        setResult("ECD_nm",  i, e);

        row = base + "," + (i + 1) + ","
            + d2s(a, 4) + "," + d2s(e, 4) + ","
            + d2s(fer[i], 4) + "," + d2s(mfer[i], 4) + ","
            + d2s(getResult("Perim.", i), 4) + ","
            + d2s(cir[i], 4) + "," + d2s(ar[i], 4) + ","
            + d2s(getResult("Round", i), 4) + ","
            + d2s(getResult("Solidity", i), 4) + ","
            + d2s(getResult("FeretAngle", i), 2) + ","
            + d2s(getResult("X", i), 4) + "," + d2s(getResult("Y", i), 4) + "\n";
        perCsv = perCsv + row;
        allCsv = allCsv + row;
    }
    updateResults();
    // written directly rather than with saveAs("Results",...), which renames the
    // Results window and would break nResults on the next image
    File.saveString(perCsv, outDir + base + "_grains.csv");

    // -- statistics ---------------------------------------------------------
    eMean = NaN; eSd = NaN; eMed = NaN; d10 = NaN; d90 = NaN;
    eMin = NaN; eMax = NaN; awEcd = NaN;
    fMean = NaN; mfMean = NaN; cMean = NaN; aMean = NaN;
    if (n > 0) {
        Array.getStatistics(ecd,  eMin, eMax, eMean, eSd);
        Array.getStatistics(fer,  q1, q2, fMean,  q3);
        Array.getStatistics(mfer, q1, q2, mfMean, q3);
        Array.getStatistics(cir,  q1, q2, cMean,  q3);
        Array.getStatistics(ar,   q1, q2, aMean,  q3);
        srt = Array.copy(ecd);
        Array.sort(srt);
        eMed = pctile(srt, 50);
        d10  = pctile(srt, 10);
        d90  = pctile(srt, 90);
        awEcd = sumA2 / sumA;
    }
    grainFrac = sumA / (fovW * fovH) * 100;

    sumCsv = sumCsv + base + "," + d2s(nmPerPx, 6) + ","
           + d2s(fovW, 2) + "," + d2s(fovH, 2) + ","
           + d2s(fovW * fovH, 1) + "," + d2s(coverage, 2) + ","
           + n + "," + d2s(eMean, 3) + "," + d2s(eSd, 3) + "," + d2s(eMed, 3) + ","
           + d2s(d10, 3) + "," + d2s(d90, 3) + "," + d2s(eMin, 3) + "," + d2s(eMax, 3) + ","
           + d2s(awEcd, 3) + "," + d2s(fMean, 3) + "," + d2s(mfMean, 3) + ","
           + d2s(cMean, 4) + "," + d2s(aMean, 4) + "," + d2s(grainFrac, 2) + "\n";

    print(base + ":");
    print("   pixel size " + d2s(nmPerPx, 5) + " nm   field of view "
          + d2s(fovW, 1) + " x " + d2s(fovH, 1) + " nm");
    print("   rolling ball " + rollPx + " px, sigma " + d2s(sigmaPx, 2)
          + " px, mask coverage " + d2s(coverage, 1) + " %");
    print("   n = " + n + "   ECD mean " + d2s(eMean, 2) + " +/- " + d2s(eSd, 2)
          + " nm   median " + d2s(eMed, 2) + " nm");
    print("   D10 " + d2s(d10, 2) + "   D90 " + d2s(d90, 2)
          + "   Feret " + d2s(fMean, 2) + " nm   circularity " + d2s(cMean, 2));

    // -- save images --------------------------------------------------------
    if (imageOpen("Drawing of " + maskTitle)) {
        selectWindow("Drawing of " + maskTitle);
        rename(base + "_outlines");
        saveAs("PNG",  outDir + base + "_outlines.png");
        saveAs("Tiff", outDir + base + "_outlines.tif");
    }
    selectWindow(maskTitle);
    saveAs("PNG",  outDir + base + "_mask.png");
    saveAs("Tiff", outDir + base + "_mask.tif");

    selectWindow(procTitle);
    saveAs("PNG",  outDir + base + "_processed.png");
    saveAs("Tiff", outDir + base + "_processed.tif");

    // grain outlines drawn on the ORIGINAL image + the ROI set itself
    if (roiManager("count") > 0) {
        roiManager("Save", outDir + base + "_ROIs.zip");
        selectWindow(orig);
        run("Select None");
        run("Duplicate...", "title=[" + base + "_overlay]");
        run("RGB Color");
        setForegroundColor(255, 255, 0);
        setLineWidth(2);
        for (r = 0; r < roiManager("count"); r++) {
            roiManager("Select", r);
            run("Draw", "slice");
        }
        run("Select None");
        saveAs("PNG", outDir + base + "_overlay.png");
    }
    roiManager("reset");

    // -- histogram -----------------------------------------------------------
    if (doHist && n > 1)
        plotHist(ecd, base + " - grain size", "Equivalent circular diameter (nm)",
                 binW, histFont, histScale, outDir + base + "_histogram.png");

    close("*");
}

// ============================ wrap up =================================
File.saveString(allCsv, outDir + "ALL_grains.csv");
File.saveString(sumCsv, outDir + "SUMMARY.csv");

setBatchMode(false);
run("Clear Results");
if (isOpen("ROI Manager")) { selectWindow("ROI Manager"); run("Close"); }

print("--------------------------------------------------------------");
print("Done. Results written to:");
print(outDir);
selectWindow("Log");
saveAs("Text", outDir + "analysis_log.txt");

// ============================ functions ===============================

// isOpen() is unreliable for hidden batch-mode images; check the image list
function imageOpen(t) {
    ts = getList("image.titles");
    for (k = 0; k < ts.length; k++)
        if (ts[k] == t) return true;
    return false;
}

function stripExt(name) {
    d = lastIndexOf(name, ".");
    if (d > 0) return substring(name, 0, d);
    return name;
}

function safeName(s) {
    out = "";
    for (i = 0; i < lengthOf(s); i++) {
        c = substring(s, i, i + 1);
        if (c == " ") c = "_";
        if (c == "," || c == "/" || c == "\\" || c == ":" || c == "*"
            || c == "?" || c == "\"" || c == "<" || c == ">" || c == "|") c = "_";
        out = out + c;
    }
    return out;
}

// convert a pixel width in an arbitrary unit to nanometres
function toNm(u, pxw) {
    if (pxw <= 0) return 0;
    lu = toLowerCase(u);
    if (lu == "nm" || lu == "nanometer" || lu == "nanometre")  return pxw;
    if (lu == "mm")                                            return pxw * 1000000;
    if (lu == "cm")                                            return pxw * 10000000;
    if (lu == "m" || lu == "meter" || lu == "metre")           return pxw * 1000000000;
    if (indexOf(lu, "micro") >= 0)                             return pxw * 1000;
    if (indexOf(lu, "angstrom") >= 0 || lu == "a")             return pxw * 0.1;
    if (lu == "pixel" || lu == "pixels" || lu == "" || lu == "inch") return 0;
    if (endsWith(lu, "m") && lengthOf(lu) == 2)                 return pxw * 1000;  // um / µm
    return 0;
}

// linear-interpolated percentile of an already-sorted array
function pctile(sorted, p) {
    m = sorted.length;
    if (m == 0) return NaN;
    if (m == 1) return sorted[0];
    idx  = (m - 1) * p / 100;
    lo   = floor(idx);
    frac = idx - lo;
    if (lo >= m - 1) return sorted[m - 1];
    return sorted[lo] * (1 - frac) + sorted[lo + 1] * frac;
}

// Histogram sized for a paper figure: the text is large RELATIVE to the plot
// frame, which is what makes it legible once Overleaf scales the PNG down to
// a column width. 'scale' then re-renders the whole thing at higher resolution
// (fonts and lines scale with it) so nothing looks pixelated in the PDF.
function plotHist(vals, ttl, xlab, bw, fs, scale, path) {
    m = vals.length;
    Array.getStatistics(vals, vmin, vmax, vmean, vsd);
    nb = maxOf(1, floor(vmax / bw) + 1);
    xs = newArray(nb);
    ys = newArray(nb);
    for (i = 0; i < nb; i++) { xs[i] = (i + 0.5) * bw; ys[i] = 0; }
    for (i = 0; i < m; i++) {
        b = floor(vals[i] / bw);
        if (b < 0) b = 0;
        if (b > nb - 1) b = nb - 1;
        ys[b] = ys[b] + 1;
    }
    Array.getStatistics(ys, ymin, ymax, ymean, ysd);

    Plot.create(ttl, xlab, "Number of grains");
    Plot.setFrameSize(760, 520);          // frame stays modest, fonts get big
    Plot.setFontSize(fs);                 // tick numbers + added text
    Plot.setAxisLabelSize(fs);            // x and y axis titles
    Plot.setLimits(0, nb * bw, 0, ymax * 1.18 + 1);
    Plot.setColor("#1f4e79", "#9dc3e6");
    Plot.setLineWidth(2);
    Plot.add("bars", xs, ys);

    // put the stats block over whichever half of the plot is emptier, so the
    // large text never lands on top of the bars
    half = floor(nb / 2);
    maxL = 0; maxR = 0;
    for (i = 0; i < nb; i++) {
        if (i < half) { if (ys[i] > maxL) maxL = ys[i]; }
        else          { if (ys[i] > maxR) maxR = ys[i]; }
    }
    tx = 0.05;
    if (maxR <= maxL) tx = 0.58;

    Plot.setColor("black");
    Plot.setFontSize(fs);
    Plot.addText("n = " + m,                        tx, 0.12);
    Plot.addText("mean = " + d2s(vmean, 2) + " nm", tx, 0.24);
    Plot.addText("SD = "   + d2s(vsd,  2) + " nm",  tx, 0.36);
    Plot.setFontSize(fs);
    Plot.show();

    if (scale > 1) {
        Plot.makeHighResolution(ttl + "_hires", scale);
        saveAs("PNG", path);
        close();          // the high-resolution copy
        close();          // the original on-screen plot
    } else {
        saveAs("PNG", path);
        close();
    }
}
