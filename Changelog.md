### 1.0.37

## ⚠ Models added, you must run a model download from the Launcher.

- HyperSwap 1a/1b/1c swapper: in the primary and secondary swapper lists, with a 256 / 512 / Auto resolution setting. 
  It surprised me, nice quality, very good at close ups of faces, can avoid using a restorer for low res media.
- GPEN restorers comeback.GPEN 256/512/1024 are again as a restorer option. 
- Upscalers: ClearReality-x4 and SPAN-Kendata-x4 under Frame Enhancer.
- XSeg 3: a new “XSeg Model” choice under DFL XSeg. The old model stays the default. (I still haven't seen different results)


### 1.0.36

- Fixed Mouth expression restorer in "expression restorer" mode. It was deforming the faces on some frames.
  Now it uses Recast if you are using it, to restore the mouth too (before it was using LivePortrait).
- Updated FFMPEG to version 9.1 (from 7.1.1). Also updated the Start_portable.bat with the new repo.
- Adjusted the automatic sharpness of "auto blend softening" in restorers: it was getting confused with low
  res files and started adding a -60 sharpness on some cases.
- Added CUDA GRAPHS as it was claimed to give great performance gains in Viso-Fusion; but in this app the reality was
  less optimistic: I got a 3 seconds total speed increase on a 1080P video on a 3080 card.
- Eyes gaze lock (recast) fixes: now it correctly moves the gaze and not the whole eyes. Also fixed the vertical slider
  as it was flipped.
- Fixed liveportrait. We don't use it in RTX mode, it runs in CUDA because it cannot run in RTX. Face editor is working
  again now.

### 1.0.35

- Fixed some bugs in the mouth expression restorer.
- Fixed some bugs on the issue scanner.
- Some changes to the automatic keypoints scale.
- NEW: "Remove Forehead Hair" option is on the "Masks" quadrant. It costs ~100MB of VRAM. This is a fixed version of 
  the "hair matting" option that was in Viso-Fusion. The advantage of this is being able to remove hair that goes below
  the line of the eyebrows, so you couldn't remove it with the border masks unless you also delete the eyebrows too.
  Impact on recording speed is very small and as said its 100MB on VRAM so its very small too.
  
### 1.0.34

- Now tensor-RTX / FP16 is the default provider if your hardware supports it, out of the box. No need to convert models to FP16 manually
  anymore since the app now defaults to them, converting them automatically. I haven't seen a notable decrease in quality and the cache generation
  speed and VRAM usage cuts are more than enough to justify them being default. If your hardware does not support tensor-RTX, you get the usual
  "select your provider" on first start.
- Fixed an eternal progress bar appearing on the target list pane on new installations when the user did not set a target path yet.
- Fixed a better first-start layout. Before the app would make a huge preview (main window) but super small left options pane.
- Now "Target videos" pane is named "Target List"

### 1.0.33

- Fixed Alphaface model not loading in FP16 despite being converted. This caused slowdowns when using tensor-RTX.
  Now speed matches tensorRT-engines.

### 1.0.32

- New "tensorRT-RTX" provider in Settings tab. Findings by the user @UnloadingVirus in Fusion's discord that the RTX implementation
  can be used for better performance were used to implement it on Viso-Lite. TensorRT-RTX seems to be SUPER faster to create the 
  cache unlike tensorRT-Engines, and models converted to FP16 can lower VRAM use by at least 30%!!!
  You will find a new “Convert ONNX to FP16” in Update / Maintenance on the launcher. I highly recommend you running the conversion.
  All original FP32 models are saved in a folder named "fp32-backup" inside the model_assets folder.
  THIS IS STILL IN TESTING BUT WORKING. 
  Check [THIS](https://github.com/gortk/VisoMaster-Lite/blob/Docu/Convert_to_FP16.md) to know how to convert to FP16 from the app.
- Fixed segments regression: the app froze when using a recording segment (was waiting for a removed option that never replied)


### 1.0.31

- New "Change Iris Color" option in Restorers tab.

### 1.0.30

- Removed the "open file location" from the contextual menu in targets pane as it feels redundant and only 
  causes a brief confusion with the more useful "open output folder" menu.
- Patches for ByteTrack detection, hopefully will reduce face flickering in some cases. 

### 1.0.29

- Replaced wrong colors in the UI to get a better uniform purple accent (some things were still using the old dark teal)

### 1.0.28

- NEW: Introducing the "Eye symmetry fix" in restorers tab. A lot of diffusion-made content may get asymmetric eyes
  some get a blurrier eye or a different shape of the iris. This "fix" will copy the best eye iris and pupil
  and paste it on the bad eye, while *trying* to keep a coherent gaze. Again, like most "fixes", its not magic so don't 
  expect perfect results; but still can save some images.
- Fine tunning of the "automatic sharpness". It should now avoid excessive blurring on certain scenarios.
- Fixed a bug since Viso-fusion that makes the right pane bigger and locks it preventing resizing when loading a 
  long name file (100+ characters).

### 1.0.27

- Many under the hood fixes.

### 1.0.26

- New Automatic Blend Softening for restorers. Like the "Automatic Keypoints Scale" but for "Auto Blend Softening".
  What this does is analize the image and try to automatically match the resolution "blur" of the original image
  and try to match the donor face to that so it doesn't look sharper or too blurry. It also controls the 
  "Sharpness" slider automatically.

### 1.0.25

- New Automatic ISO simulation. Like the "Automatic Keypoints Scale" but for ISO adjustments.

### 1.0.24

- Removed face swap models InStyleSwapper (all), DeepFaceLive, SimSwap512, GhostFace, CSCS.
- Removed landmark models 5, 68, 3d68, 98 and 106

### 1.0.23

- Removed restorer models that became redundant, are too heavy or worse than the main ones: VQFR-v2, OSDFace, and GPEN at 256, 
  512, 1024 and 2048.
- Code cleaning, removed dead code inherited.

### 1.0.22

- Various fixes. Most prominent is the "Profile Guard" that was creating a "halo" effect of contrast/brightness
  around the face in certain situations.
- Adjusted the "automatic keypoints detection" to give it more headroom for the values it can use.

### 1.0.21

- NEW: ISO noise simulator. It replaces the old Noise (Later renamed ISO simulator) with the new ISO simulator. 
       This will add real looking iso noise to the image instead of grainy colorful noise as it did before.
	   It has 3 sliders to fine tune it.

### 1.0.20

- UI changes for "Face Editor" and "Restorers" tabs. Removed redundant or useless options. Renamed options the best I could to make sense out of them.
  Added and modified tooltips for all options in an effort to make the app more user friendly.

### 1.0.19

- UI changes for "Face Swap" tab. Removed redundant or useless options. Renamed options the best I could to make sense out of them.
  Added and modified tooltips for all options in an effort to make the app more user friendly.

### 1.0.18

- More high res swaps optimizations for those that do those kind of jobs. Again, nothing super perceptible.
- Fixed the tensor engines creation pop up so it doesn't display that stray log line on the bottom of the window.

### 1.0.17

- NEW: Extension manager. Now you can download and update extension from inside the app like in Stable Diffusion.
  You can use the "official" repo or set one you know.

### 1.0.16

- NEW: "Automatic Keypoints Scale" under "Face Adjustments" (Face Swap tab). 
  This new feature will automatically do a pass on each frame to determine the best alignment
  for the donor face on the target face, results are subtle and it will cost one inference per frame
  so recordings will be slightly slowed down. Recommended on short clips/gifs/static images 
  rather than longer videos but can be used anyway. If you use the manual mode it will not cost extra 
  inference time (like before) since it uses one manual set value for all the video regardless of the current frame.


### 1.0.15

- Small patches for small performance. Not going to lie its more like "code cleaning" than perceptible speed
  gains. Maybe people using videos from 1080p onwards may see a little improvement in video playback.
  Also people that still use faces instead of embeddings should find that the app loads a little faster.
- Removed obsolete/unnecessary options in Settings: 
  eliminate "number of streams" from settings
  eliminate "set custom video playback fps" from settings
  eliminate "threatre mode uses fullscreen" from settings
  eliminate "auto save workspace" from settings
  eliminate "auto save last workspace" from settings
  eliminate "track markers on video seek"
- Fixed segments not loading their individual settings  


### 1.0.14

- NEW: modular detachable windows for each pane control. Now you can click the detach icon on any section
  and drag it away from its dock position to keep it always at hand. Click the detach icon to re-attach it.
- Optimized session saving at exit, now the app will not compute hashes for every k/v map that didn't change.
  In other words it should be slightly faster when closing the app if you have embeddings with k/v maps.


### 1.0.13

- Fixed leftover shortcut key to fullscreen mode causing a benign error in the console (still trying to trigger 
  the fullscreen mode after its removal.
- Fixed wrong tooltips for the segment navigation buttons, now the reference "segments" not "markers".
- Added tooltips for the step-skip buttons that had none. Now they tell the user that the skip steps is set
  on the Settings -> Frame skip step setting.  
- Reconfigured some hotkeys to make them more "WASD" friendly: A,D = move 1 frame (back,forward) E,Q = move to 
  the next segment (back,forward). The rest are the same: S = toggle swap R = record SPACE = play/pause. Removed
  the fullscreen key.


### 1.0.12

- Hardened workspace loading to HOPEFULLY definetly fix the last_workspace.json file not being loaded/overwritten with 
  defaults if: some option is not in the app anymore (code changes) or when closing the app with a target media still 
  loaded in it.
- Removed the leftover "Theater mode" in the View menu
- New splash screen when loading the app.


### 1.0.11

- New UI recoloring. Nothing special here.

### 1.0.10

- New UI layout. Some will hate it, some will like it, but I think in the long run it will be better. We have to 
  get acustomed to it.
- New "Open output folder" when right clicking a target file, if "Subfolder using embedding name" is ON it will open the 
  output folder for the current selected embedding, if no embeddings are used, it defaults to the configured output folder.
- Fix: now no settings are shown in the menu for face editor if the main toggle is OFF
- New tooltip explaining the segment creation mechanics when the user hovers over "create segment"
- Settings: "Cluster output by source name" -> "Subfolder using embedding name" (just renamed it)

### 1.0.9

- Added new feature: tags for embeddings. Now you can right click on an embedding file and then "Tag", this will
  open a pop up where you can put persistent tags to your embeddings. The search function for embeddings now also searches
  tags so you can now have easy access to certain type of embeddings when you need them e.g "brown eyes" will bring 
  up the embeddings of people who have brown eyes (if you tagged them).
- Separated embeddings from the last_workspace file to a separate "last_workspace_embeddings.jsonl" file that will now
  contain your embeddings, so sharing the "last_workspace" file should not be a risk of privacy. ⚠ Always check your file
  before sharing. In cases with many embeddings loaded (my case) it was bloating the last_workspace file by 5 MB. Now 
  it weights around 32 kb.
- Lazy loading of embedding tabs; now the app loads all your tabs but doesn't really load the embeddings inside them until
  you activate the tab. This should speed up a little more the startup times if you auto-loading your workspace. 

### 1.0.8

- Added a popup window when generating tensorrt engines (the tensor cache)

### 1.0.7

- Added a "Temporal Color Smoothing" toggle under "Textures and colors" in "Face Swap" tab to configure it
  and turn it OFF if needed. It only runs for videos, not stills. Hopefully this fixes "solarized" swaps in
  certain bright videos.
- Fix for texture transfer in MODE 2 which solarized the videos if activated - Thanks @Alex1969 for reporting
  
### 1.0.6

- Fixed "Edit Faces" toggle not unloading its models when turning it OFF.
- Added new "Camera Gaze Lock" for recast mode, this saves you from having to turn on face editor
  just to fix badly detected pupils. Don't expect this to make your videos magically always gaze
  to the camera, as its more like a manual fix when required.
- Better, more precise seek bar, with frame ruler that adapts to zoom controls.
- Fixed the seek bar head that was conflicting with the segments so dragging it may cause segments to
  be unwillingly interacted with.
- Better UI rearrangement 

### 1.0.5

- Fixed the annoying toast "Cannot auto-load target media while an issue scan is running" when the
  issue scanner is running.
- Fixed issue where the "scan for issues" would mark "bad frames" but when the user stands over those 
  frames, the swap is still done correctly. Now those are not detected and the output video gets the 
  full swap instead of dropping those frames.  
- Even more patching done to prevent last_workspace.json from getting corrupted. I'm afraid this can 
  be a repeated theme as the issue seems rather random at the moment, so its difficult to test.
- Enabling the "auto mouth expression" no longer freezes the app. 
- New: no more markers. Now the user has a mouse dragging mechanic to create segments.
								
### 1.0.4

- Hopefully fixed the bug where sometimes the last_workspace.json gets corrupted and replaced with a defaults copy.
- Added the first 'official' extension: inpainting.
- Fixed the long (unnecessary) menu that appeared in the profiles in face editor.

### 1.0.3

- A lot of code refactor to try to separate ui threads
- Fixed "drop files here..." appearing in the target pane after files are loaded in it
- Added a new "Loading..." transparent watermark on the preview when the app is loading models.
- Added a simple splash screen when the app is loading.
- Hopefuly Fix the K/V map that survives face removal.
  current_kv_tensors_map on the main window can still point at the removed face’s assigned_kv_map, so the tensors stay on the GPU. (memory leak)

### 1.0.2

- Added a basic extensions support. In the new 'extensions' folder you will find an example extension
  open it to read more info on extensions. Change its name removing the leading "_" and it will become
  active.

### 1.0.1

- Re added target pane search: made a simple search like for the embeddings, no extra filtering.
- The app will no longer try to "play" an image file if the user clicks it in the preview window.
- The app now saves the size of the thumbnails in the target pane.

### Initial release 1.0.0

Removed:
- Search in the target pane
- Screenshots (we simply use the 'save image' for that)
- Hair Matting model (never seen any changes for me despite loading the model)
- Webcam usage.
- 'Glass Studio' theme
- Theater mode
- Fullscreen mode
- Jobs (still can do batches but no programmed jobs)
- MCP integration
- No more contextual menu over the video (right click menu). Right click + hold now pans over the media.

Added:
- Merged the last pull request from (@Masterofobzene) with a fix for the panes not being resizable
- Target pane now dynamically resizes the thumbnail previews with ctrl + wheel (@Masterofobzene)
- Small dedicated new icons for single-frame steps from @Smakaho
