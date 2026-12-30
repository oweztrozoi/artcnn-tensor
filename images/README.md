# The pictures in this folder

They are small, enlarged parts of two stills which Studio Ghibli offers on its own website, with the note that they may be used freely within the bounds of
common sense (「画像は常識の範囲でご自由にお使いください」):

- `networks-lines.png`: [Kiki's Delivery Service](https://www.ghibli.jp/works/majo/), still `majo014.jpg`,
  © 1989 Eiko Kadono/Hayao Miyazaki/Studio Ghibli, N
- `original-eye.png`, `networks-eye.png`: [When Marnie Was There](https://www.ghibli.jp/works/marnie/), still `marnie026.jpg`,
  © 2014 Joan G. Robinson/Keiko Niwa/Studio Ghibli, NDHDMTK

**They are not under the MIT License of this repository.** All rights stay with their owners, and Studio Ghibli has nothing to do with this project. They
are here only so that the shaders can be compared.

Changed: the stills (JPEG, 1920x1038) were converted to 4:2:0 video, doubled by the shaders, cut out and enlarged another 3 times without smoothing. Where a
shader doubles luma only, colour was enlarged with a bicubic filter; so it was for normal scaling, where
luma was doubled with a Lanczos filter. The labels and the pictures of the difference were added.
