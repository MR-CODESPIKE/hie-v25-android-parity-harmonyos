import { photoAccessHelper } from '@kit.MediaLibraryKit';
import image from '@ohos.multimedia.image';
import fs from '@ohos.file.fs';
import { HIE_NATIVE, CropResult } from './NativeHie';
import { camera, cameraPicker } from '@kit.CameraKit';
import { common } from '@kit.AbilityKit';

export async function takeAndClassifyLeaf(context: common.UIAbilityContext): Promise<CropResult> {
  const shot = await cameraPicker.pick(context, [cameraPicker.PickerMediaType.PHOTO],
    { cameraPosition: camera.CameraPosition.CAMERA_POSITION_BACK });
  if (!shot.resultUri) throw new Error('No photo taken');
  return classifyUri(shot.resultUri);
}

export async function chooseAndClassifyLeaf(): Promise<CropResult> {
  const options: photoAccessHelper.PhotoSelectOptions = { MIMEType: photoAccessHelper.PhotoViewMIMETypes.IMAGE_TYPE, maxSelectNumber: 1 };
  const viewPicker = new photoAccessHelper.PhotoViewPicker();
  const result = await viewPicker.select(options);
  if (!result.photoUris || result.photoUris.length === 0) throw new Error('No photo selected');
  return classifyUri(result.photoUris[0]);
}

async function classifyUri(uri: string): Promise<CropResult> {
  const file = fs.openSync(uri, fs.OpenMode.READ_ONLY);
  const source = image.createImageSource(file.fd);
  const pixelMap = await source.createPixelMap({ desiredSize: { width: 224, height: 224 }, desiredPixelFormat: image.PixelMapFormat.RGBA_8888, editable: false });
  const pinfo = await pixelMap.getImageInfo();
  const w = pinfo.size.width; const h = pinfo.size.height;
  const rgba = new ArrayBuffer(w * h * 4);
  await pixelMap.readPixelsToBuffer(rgba);
  const src = new Uint8Array(rgba); const rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < src.length; i += 4, j += 3) { rgb[j] = src[i]; rgb[j + 1] = src[i + 1]; rgb[j + 2] = src[i + 2]; }
  const answer = HIE_NATIVE.classify(rgb, w, h);
  pixelMap.release(); source.release(); fs.closeSync(file);
  return answer;
}
