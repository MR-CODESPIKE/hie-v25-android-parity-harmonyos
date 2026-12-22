import { photoAccessHelper } from '@kit.MediaLibraryKit';
import image from '@ohos.multimedia.image';
import { HIE_NATIVE, CropResult } from './NativeHie';

export async function chooseAndClassifyLeaf(): Promise<CropResult> {
  const options: photoAccessHelper.PhotoSelectOptions = { MIMEType: photoAccessHelper.PhotoViewMIMETypes.IMAGE_TYPE, maxSelectNumber: 1 };
  const viewPicker = new photoAccessHelper.PhotoViewPicker();
  const result = await viewPicker.select(options);
  if (!result.photoUris || result.photoUris.length === 0) throw new Error('No photo selected');
  const uri = result.photoUris[0];
  const source = image.createImageSource(uri);
  const info = await source.getImageInfo();
  const pixelMap = await source.createPixelMap({ desiredSize: { width: Math.min(info.size.width, 640), height: Math.min(info.size.height, 640) }, editable: false });
  const pinfo = await pixelMap.getImageInfo();
  const w = pinfo.size.width; const h = pinfo.size.height;
  const rgba = new ArrayBuffer(w * h * 4);
  await pixelMap.readPixelsToBuffer(rgba);
  const src = new Uint8Array(rgba); const rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < src.length; i += 4, j += 3) { rgb[j] = src[i]; rgb[j + 1] = src[i + 1]; rgb[j + 2] = src[i + 2]; }
  const answer = HIE_NATIVE.classify(rgb, w, h);
  pixelMap.release(); source.release();
  return answer;
}
