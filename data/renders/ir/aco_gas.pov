#version 3.7;
global_settings { assumed_gamma 1.0 }
background { rgbt <1,1,1,1> }
camera { orthographic location <0.138,-0.362,-40> look_at <0.138,-0.362,0> right x*6.000 up y*6.000 }
light_source { <-20,30,-40> color rgb 0.95 area_light <4,0,0>,<0,4,0>,4,4 adaptive 1 jitter }
light_source { <30,5,-30> color rgb 0.35 shadowless }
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
