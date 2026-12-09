# Quick differences between this fork and Viso-Fusion at December 9/2026


## ADDITIONS

\+ Relabeled options. Some of the options did not have congruent names with what they really do.

\+ Informative tooltips redone with recommendations for new users that never used the app and warnings.

\+ Click & Drag segments creation. No more markers.

\+ Tabs above.

\+ Better feedback for the user when the app is loading models.

\+ Extension support: many features can be added in an optional way.

\+ Job Manager is now an extension.

\+ New UI accent color and re-arrangements.

\+ Independently detachable control sections (create floating windows with controls)

\+ You can now stack the same restorer 2 times without VRAM penalty while having the quality gains.

\+ Automatic keypoints scale size detection and correction per frame (toggleable).

\+ ISO noise simulator replacing the Noise option. Simulates ISO noise instead of adding diffussed colorful noise.

\+ Target pane now dynamically resizes the thumbnail previews with ctrl + wheel

\+ A lot of code refactor to try to separate ui threads.

\+ Fixed the last_workspace.json corrupting itself from time to time.

\+ Added new "Camera Gaze Lock" for recast mode.

\+ Better, more precise seek bar, with frame ruler that adapts to zoom controls.

\+ Added a "Temporal Color Smoothing" toggle under "Textures and colors" in "Face Swap". Helps reducing color flickering on faces.

\+ Tags for embeddings. Now you can right click on an embedding file and then "Tag" it so you can search for tags too.

\+ Separated embeddings from the last_workspace file to a separate "last_workspace_embeddings.jsonl". Embeddings were bloating the workspace file a lot.

\+ Lazy loading of embedding tabs; now the app loads all your tabs but doesn't really load the embeddings inside them until
   you activate the tab, directly translating in a faster startup.

\+ New "Open output folder" when right clicking a target file. It will open the target embedding-named-folder in case you have that option 
   activated; if not, it will fallback to your configured output folder.

\+ Reconfigured some hotkeys to make them more "WASD" friendly: A,D = move 1 frame (back,forward) E,Q = move to 
   the next segment (back,forward). The rest are the same: S = toggle swap R = record SPACE = play/pause. Removed
   the fullscreen key.
   
\+ Extension manager. Now you can download and update extensions from inside the app like in Stable Diffusion.
 
 
 
 
## REMOVALS 

 
\- Webcam support.

\- Job Manager. (now its an optional extension)

\- Screenshots button.

\- "Makeup" section in Face Editor.

\- Filters in target pane.

\- Hair Matting option.

\- 'Glass Studio' theme.

\- Theater mode /Fullscreen mode (now its an extension)

\- MCP integration.

\- No more contextual menu over the video (right click menu). Right click + hold now pans over the media.

\- Eliminate "number of streams" from settings
 
\- Eliminate "set custom video playback fps" from settings
   
\- Eliminate "threatre mode uses fullscreen" from settings

\- Eliminate "auto save workspace" from settings

\- Eliminate "auto save last workspace" from settings

\- Eliminate "track markers on video seek"

\- UI changes for "Face Swap", "Face Editor" and "Restorers" tabs. Removed redundant or useless options.

\- Removed restorer models that became redundant, are too heavy or worse than the main ones: VQFR-v2, OSDFace, and GPEN at 256, 
   512, 1024 and 2048.

\- Removed face swap models InStyleSwapper (all), DeepFaceLive, SimSwap512, GhostFace, CSCS.

\- Removed landmark models 5, 68, 3d68, 98 and 106.




The app also went through many internal code fixes and cleanup, but its assumed that Viso-Fusion is doing that too.
Memory leaks are not seen anymore.
"Profile Guard" that was creating a "halo" effect of contrast/brightness around the face in certain situations, now its fixed.
