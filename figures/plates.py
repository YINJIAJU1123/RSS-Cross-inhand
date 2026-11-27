"""Set the native hand renders and the final 30-object contact sheet for print."""
import io
import sys
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageChops, ImageOps
import fitz

OUT=Path(__file__).resolve().parent
HANDS=['Revo3','LEAP','Allegro','Wuji','Shadow','Sharpa']
HELD=['Rubik’s cube','Apple','Lemon','Mini soccer ball','Die','Softball']
NAMES=['Apple','Lemon','Peach','Pear','Orange','Plum','Mini soccer ball','Softball','Die','Marble B',
       'Rubik’s cube','Dodeca puzzle','Mottled ball','Cream jar','Mangosteen','Citrus','Tomato','Corner block','Stepped block','Studded brick',
       'USB adapter','Ape figurine','Round figurine','Mine cart','Duck','Marked ball','Offset puzzle','Dial timer','Walnut','Trimmed garlic']
def put_image(page,rect,im):
    rgb=Image.new('RGB',im.size,'white')
    if im.mode=='RGBA':rgb.paste(im,mask=im.getchannel('A'))
    else:rgb.paste(im)
    rgb.thumbnail((800,800),Image.Resampling.LANCZOS)
    stream=io.BytesIO();rgb.save(stream,format='JPEG',quality=95,subsampling=0)
    page.insert_image(rect,stream=stream.getvalue())
def label(page,x,y,w,word,size,bold=False):
    word=word.replace('’',"'");name='hebo' if bold else 'helv'
    left=x+(w-fitz.get_text_length(word,fontname=name,fontsize=size))/2
    page.insert_text((left,y),word,fontname=name,fontsize=size,color=(.09,.18,.21))
def hand_plate(stem,cols):
    cw,ch=168,186;doc=fitz.open();page=doc.new_page(width=cw*cols,height=ch*(6//cols))
    for i,(h,obj) in enumerate(zip(HANDS,HELD)):
        x=i%cols*cw;y=i//cols*ch;im=Image.open(OUT/'hands'/(h.lower()+'.png'))
        im=im.crop(im.getchannel('A').getbbox());put_image(page,fitz.Rect(x+3,y+2,x+cw-3,y+145),im)
        label(page,x,y+162,cw,h,15,True);label(page,x,y+179,cw,obj,12)
    doc.save(OUT/(stem+'.pdf'));page.get_pixmap(matrix=fitz.Matrix(3,3)).save(OUT/(stem+'.png'))
def object_plate(src):
    sheet=Image.open(src);doc=fitz.open();cw,ch=80,82;page=doc.new_page(width=cw*10,height=ch*3)
    for i,name in enumerate(NAMES):
        x=34+i%6*242;y=145+i//6*211;im=sheet.crop((x+7,y+4,x+224,y+136)).convert('RGB')
        mask=ImageChops.difference(im,Image.new('RGB',im.size,im.getpixel((0,0)))).convert('L').point(lambda v:255 if v>22 else 0)
        im=im.crop(mask.getbbox());u=i%10*cw;v=i//10*ch
        put_image(page,fitz.Rect(u+5,v+4,u+cw-5,v+ch-17),im);label(page,u,v+ch-3,cw,name,9.4)
    # Embed the plate labels as Type 1 subsets under the conference PDF rules.
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)/'object-plate.pdf'
        doc.save(raw)
        subprocess.run(['gs','-q','-dBATCH','-dNOPAUSE','-sDEVICE=pdfwrite',
                        '-dCompatibilityLevel=1.5','-dEmbedAllFonts=true',
                        '-dSubsetFonts=true',f'-sOutputFile={OUT / "objects.pdf"}',
                        '-c','<</NeverEmbed []>> setdistillerparams','-f',str(raw)],check=True)
if __name__=='__main__':
    hand_plate('six-hands',3);hand_plate('hands-strip',6);object_plate(sys.argv[1])
    # Preserve existing pipeline montage crop coordinates.
    thumb=Image.new('RGB',(648,276),'white')
    for i,h in enumerate(HANDS):
        im=Image.open(OUT/'hands'/(h.lower()+'.png'));im=im.crop(im.getchannel('A').getbbox());im.thumbnail((209,134),Image.Resampling.LANCZOS)
        thumb.paste(im,(216*(i%3)+(216-im.width)//2,138*(i//3)+(138-im.height)//2),im)
    thumb.save(OUT/'morphologies.jpg',quality=96)
