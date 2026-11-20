#version 3.7;
global_settings { assumed_gamma 1.0 }
background { rgbt <1,1,1,1> }
camera { orthographic location <0.332,-1.161,-40> look_at <0.332,-1.161,0> right x*11.341 up y*11.341 }
light_source { <-20,30,-40> color rgb 0.95 area_light <4,0,0>,<0,4,0>,4,4 adaptive 1 jitter }
light_source { <30,5,-30> color rgb 0.35 shadowless }
sphere { <-0.4669,-1.3739,-3.3895>, 0.36 pigment { rgbt <0.86,0.16,0.13,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <-0.6897,-2.5426,-3.3386>, 0.38 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <0.2595,-3.6044,-2.7445>, 0.38 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <-2.0312,-3.0417,-3.8782>, 0.38 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <0.5952,-3.2999,-1.7635>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <-0.0362,-4.6648,-2.8068>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <1.1328,-3.5277,-3.4015>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <-2.8895,-2.7205,-3.2462>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <-2.1987,-2.4867,-4.7868>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <-2.1128,-4.1314,-4.0361>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <3.5525,1.3786,-0.9907>, 0.36 pigment { rgbt <0.86,0.16,0.13,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <2.9200,2.0151,-1.8412>, 0.38 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <2.4396,1.3830,-3.0901>, 0.38 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <2.4461,3.3753,-1.6765>, 0.38 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <1.3287,1.4411,-3.2465>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <2.9315,1.8767,-4.0057>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <2.7598,0.3604,-3.0934>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <2.7730,4.0093,-2.5487>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <1.2850,3.5489,-1.6672>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <2.8663,3.8267,-0.7957>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <-0.2684,-3.9462,0.5594>, 0.36 pigment { rgbt <0.86,0.16,0.13,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <0.1121,-4.4528,1.5857>, 0.38 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <-0.6483,-5.5222,2.2754>, 0.38 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <1.3878,-3.9937,2.3207>, 0.38 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <-1.6129,-5.8699,1.8409>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <-0.0176,-6.3318,2.4784>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <-0.9508,-5.1261,3.2875>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <1.0235,-3.1130,2.9784>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <1.7135,-4.7523,3.0776>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <2.1827,-3.6644,1.6095>, 0.23 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
sphere { <0.0000,1.1880,-0.2525>, 0.36 pigment { rgb <0.86,0.16,0.13> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
sphere { <0.0000,0.0000,0.0000>, 0.38 pigment { rgb <0.3,0.31,0.34> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
sphere { <-1.2114,-0.7599,0.4391>, 0.38 pigment { rgb <0.3,0.31,0.34> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
sphere { <1.1829,-0.9232,-0.3217>, 0.38 pigment { rgb <0.3,0.31,0.34> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
sphere { <-1.8671,-0.1058,1.0207>, 0.23 pigment { rgb <0.9,0.9,0.92> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
sphere { <-1.6743,-1.1496,-0.4496>, 0.23 pigment { rgb <0.9,0.9,0.92> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
sphere { <-0.7998,-1.6403,1.0067>, 0.23 pigment { rgb <0.9,0.9,0.92> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
sphere { <2.1429,-0.3339,-0.2316>, 0.23 pigment { rgb <0.9,0.9,0.92> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
sphere { <1.2020,-1.9117,0.2436>, 0.23 pigment { rgb <0.9,0.9,0.92> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
sphere { <1.0550,-1.2625,-1.3594>, 0.23 pigment { rgb <0.9,0.9,0.92> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
cylinder { <-0.4669,-1.3739,-3.3895>, <-0.5783,-1.9582,-3.3641>, 0.11 pigment { rgbt <0.86,0.16,0.13,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-0.5783,-1.9582,-3.3641>, <-0.6897,-2.5426,-3.3386>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-0.6897,-2.5426,-3.3386>, <-0.2151,-3.0735,-3.0415>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-0.2151,-3.0735,-3.0415>, <0.2595,-3.6044,-2.7445>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-0.6897,-2.5426,-3.3386>, <-1.3605,-2.7921,-3.6084>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-1.3605,-2.7921,-3.6084>, <-2.0312,-3.0417,-3.8782>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <0.2595,-3.6044,-2.7445>, <0.4273,-3.4521,-2.2540>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <0.4273,-3.4521,-2.2540>, <0.5952,-3.2999,-1.7635>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <0.2595,-3.6044,-2.7445>, <0.1117,-4.1346,-2.7756>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <0.1117,-4.1346,-2.7756>, <-0.0362,-4.6648,-2.8068>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <0.2595,-3.6044,-2.7445>, <0.6962,-3.5660,-3.0730>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <0.6962,-3.5660,-3.0730>, <1.1328,-3.5277,-3.4015>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-2.0312,-3.0417,-3.8782>, <-2.4603,-2.8811,-3.5622>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-2.4603,-2.8811,-3.5622>, <-2.8895,-2.7205,-3.2462>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-2.0312,-3.0417,-3.8782>, <-2.1150,-2.7642,-4.3325>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-2.1150,-2.7642,-4.3325>, <-2.1987,-2.4867,-4.7868>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-2.0312,-3.0417,-3.8782>, <-2.0720,-3.5865,-3.9572>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-2.0720,-3.5865,-3.9572>, <-2.1128,-4.1314,-4.0361>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <3.5525,1.3786,-0.9907>, <3.2363,1.6969,-1.4160>, 0.11 pigment { rgbt <0.86,0.16,0.13,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <3.2363,1.6969,-1.4160>, <2.9200,2.0151,-1.8412>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.9200,2.0151,-1.8412>, <2.6798,1.6991,-2.4657>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.6798,1.6991,-2.4657>, <2.4396,1.3830,-3.0901>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.9200,2.0151,-1.8412>, <2.6830,2.6952,-1.7589>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.6830,2.6952,-1.7589>, <2.4461,3.3753,-1.6765>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.4396,1.3830,-3.0901>, <1.8841,1.4121,-3.1683>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <1.8841,1.4121,-3.1683>, <1.3287,1.4411,-3.2465>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.4396,1.3830,-3.0901>, <2.6856,1.6299,-3.5479>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.6856,1.6299,-3.5479>, <2.9315,1.8767,-4.0057>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.4396,1.3830,-3.0901>, <2.5997,0.8717,-3.0918>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.5997,0.8717,-3.0918>, <2.7598,0.3604,-3.0934>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.4461,3.3753,-1.6765>, <2.6095,3.6923,-2.1126>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.6095,3.6923,-2.1126>, <2.7730,4.0093,-2.5487>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.4461,3.3753,-1.6765>, <1.8655,3.4621,-1.6718>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <1.8655,3.4621,-1.6718>, <1.2850,3.5489,-1.6672>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.4461,3.3753,-1.6765>, <2.6562,3.6010,-1.2361>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <2.6562,3.6010,-1.2361>, <2.8663,3.8267,-0.7957>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-0.2684,-3.9462,0.5594>, <-0.0782,-4.1995,1.0725>, 0.11 pigment { rgbt <0.86,0.16,0.13,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-0.0782,-4.1995,1.0725>, <0.1121,-4.4528,1.5857>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <0.1121,-4.4528,1.5857>, <-0.2681,-4.9875,1.9306>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-0.2681,-4.9875,1.9306>, <-0.6483,-5.5222,2.2754>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <0.1121,-4.4528,1.5857>, <0.7500,-4.2233,1.9532>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <0.7500,-4.2233,1.9532>, <1.3878,-3.9937,2.3207>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-0.6483,-5.5222,2.2754>, <-1.1306,-5.6961,2.0582>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-1.1306,-5.6961,2.0582>, <-1.6129,-5.8699,1.8409>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-0.6483,-5.5222,2.2754>, <-0.3330,-5.9270,2.3769>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-0.3330,-5.9270,2.3769>, <-0.0176,-6.3318,2.4784>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-0.6483,-5.5222,2.2754>, <-0.7996,-5.3242,2.7815>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <-0.7996,-5.3242,2.7815>, <-0.9508,-5.1261,3.2875>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <1.3878,-3.9937,2.3207>, <1.2057,-3.5534,2.6495>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <1.2057,-3.5534,2.6495>, <1.0235,-3.1130,2.9784>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <1.3878,-3.9937,2.3207>, <1.5507,-4.3730,2.6991>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <1.5507,-4.3730,2.6991>, <1.7135,-4.7523,3.0776>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <1.3878,-3.9937,2.3207>, <1.7852,-3.8291,1.9651>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <1.7852,-3.8291,1.9651>, <2.1827,-3.6644,1.6095>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.55> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } no_shadow }
cylinder { <0.0000,1.1880,-0.2525>, <0.0000,0.5940,-0.1263>, 0.11 pigment { rgbt <0.86,0.16,0.13,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <0.0000,0.5940,-0.1263>, <0.0000,0.0000,0.0000>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <0.0000,0.0000,0.0000>, <-0.6057,-0.3799,0.2195>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <-0.6057,-0.3799,0.2195>, <-1.2114,-0.7599,0.4391>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <0.0000,0.0000,0.0000>, <0.5914,-0.4616,-0.1609>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <0.5914,-0.4616,-0.1609>, <1.1829,-0.9232,-0.3217>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <-1.2114,-0.7599,0.4391>, <-1.5392,-0.4328,0.7299>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <-1.5392,-0.4328,0.7299>, <-1.8671,-0.1058,1.0207>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <-1.2114,-0.7599,0.4391>, <-1.4429,-0.9547,-0.0053>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <-1.4429,-0.9547,-0.0053>, <-1.6743,-1.1496,-0.4496>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <-1.2114,-0.7599,0.4391>, <-1.0056,-1.2001,0.7229>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <-1.0056,-1.2001,0.7229>, <-0.7998,-1.6403,1.0067>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <1.1829,-0.9232,-0.3217>, <1.6629,-0.6286,-0.2767>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <1.6629,-0.6286,-0.2767>, <2.1429,-0.3339,-0.2316>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <1.1829,-0.9232,-0.3217>, <1.1924,-1.4175,-0.0390>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <1.1924,-1.4175,-0.0390>, <1.2020,-1.9117,0.2436>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <1.1829,-0.9232,-0.3217>, <1.1189,-1.0929,-0.8406>, 0.11 pigment { rgbt <0.3,0.31,0.34,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <1.1189,-1.0929,-0.8406>, <1.0550,-1.2625,-1.3594>, 0.11 pigment { rgbt <0.9,0.9,0.92,0.0> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }  }
cylinder { <0.0000,1.6575,-0.3523>, <0.0000,2.0977,-0.4459>, 0.075 pigment { rgb <0.706,0.345,0.106> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
cone { <0.0000,2.0977,-0.4459>, 0.20, <0.0000,2.4890,-0.5290>, 0 pigment { rgb <0.706,0.345,0.106> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
cylinder { <-0.0000,-0.4891,0.1040>, <-0.0000,-0.9292,0.1975>, 0.075 pigment { rgb <0.706,0.345,0.106> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
cone { <-0.0000,-0.9292,0.1975>, 0.20, <-0.0000,-1.3205,0.2807>, 0 pigment { rgb <0.706,0.345,0.106> } finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 } }
