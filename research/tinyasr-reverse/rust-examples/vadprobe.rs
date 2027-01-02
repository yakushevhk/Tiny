use std::fs;
fn wav16(path: &str) -> Vec<f32> {
    let b = fs::read(path).unwrap(); let mut pos=12; let mut data=&b[..];
    while pos+8<=b.len(){let n=u32::from_le_bytes(b[pos+4..pos+8].try_into().unwrap()) as usize;if &b[pos..pos+4]==b"data"{data=&b[pos+8..pos+8+n];break}pos+=8+n+(n&1)}
    data.chunks_exact(2).map(|x| i16::from_le_bytes([x[0],x[1]]) as f32/32768.0).collect()
}
fn main(){
 let vad=tinyasr::Vad::from_onnx(&fs::read("/tmp/tinyasr-models/silero_vad.onnx").unwrap()).unwrap();
 let x=wav16("/tmp/tinyasr-models/mtedx16.wav");
 let mut st=tinyasr::VadState::new();
 for (i,ch) in x.chunks(512).enumerate(){
  if ch.len()<512{break}
  let p=vad.chunk(&mut st,ch);
  let rms=(ch.iter().map(|v|v*v).sum::<f32>()/ch.len() as f32).sqrt();
  println!("{:4} {:5.2}s p={:.4} rms={:.5}",i,i as f32*0.032,p,rms);
 }
}
